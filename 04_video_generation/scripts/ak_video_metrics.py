import argparse, json, os, subprocess, sys
import numpy as np, torch, torch.nn.functional as F
from scipy import linalg
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from halfsphere.metrics import HalfLPIPS
ap = argparse.ArgumentParser()
ap.add_argument("--media", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--i3d", required=True)
A = ap.parse_args()
C, OUT = A.media, A.out
os.makedirs(OUT, exist_ok=True)
dev = torch.device("cuda")
NAMES = {"pf": "FrameNet-PF", "pf_flow": "FrameFlow-PF", "ar": "FrameNet-AR", "ar_flow": "FrameFlow-AR"}


def strips(key):
    idx = json.load(open(f"{C}/{key}/index.json"))["renders"]
    st = max(r["step"] for r in idx)
    rows = {r["split"]: r for r in idx if r["step"] == st}
    real, red, gen = [], [], []
    for s in sorted(rows):
        raw = subprocess.run(["ffmpeg", "-v", "error", "-i", f"{C}/{key}/{os.path.basename(rows[s]['file'])}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
        v = torch.from_numpy(np.frombuffer(raw, np.uint8).reshape(-1, 768, 1280, 3).copy()).permute(0, 3, 1, 2)
        for c in range(5):
            sl = slice(c * 256, (c + 1) * 256)
            real.append(v[:, :, 0:256, sl]); red.append(v[:, :, 256:512, sl]); gen.append(v[:, :, 512:768, sl])
    return st, torch.stack(real), torch.stack(red), torch.stack(gen)


def frechet(a, b):
    mu1, mu2 = a.mean(0), b.mean(0)
    s1, s2 = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    cs = linalg.sqrtm(s1 @ s2)
    cs = cs[0] if isinstance(cs, tuple) else cs
    return float(((mu1 - mu2) ** 2).sum() + np.trace(s1 + s2 - 2 * cs.real))


i3d = torch.jit.load(A.i3d).eval().to(dev)


@torch.no_grad()
def i3d_feats(v):
    out = []
    for x in v:
        x = x.to(dev).float() / 127.5 - 1
        x = F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False)
        out.append(i3d(x.permute(1, 0, 2, 3)[None], rescale=False, resize=False, return_features=True).cpu())
    return torch.cat(out).numpy().astype(np.float64)


from transformers import AutoModel
dino = AutoModel.from_pretrained("facebook/dinov3-vits16plus-pretrain-lvd1689m", local_files_only=True).to(dev).eval()
MU = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1); SD = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)


@torch.no_grad()
def dino_feats(v):
    x = v.reshape(-1, *v.shape[2:])
    out = []
    for i in range(0, len(x), 64):
        b = F.interpolate(x[i:i + 64].to(dev).float() / 255, size=224, mode="bicubic", align_corners=False).clamp(0, 1)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out.append(dino(pixel_values=(b - MU) / SD).last_hidden_state[:, 0].float().cpu())
    return torch.cat(out).numpy().astype(np.float64)


lp = HalfLPIPS(dev)


@torch.no_grad()
def lpips(a, b):
    a, b = a.reshape(-1, *a.shape[2:]), b.reshape(-1, *b.shape[2:])
    vals = [lp.full(a[i:i + 64].to(dev).float() / 127.5 - 1, b[i:i + 64].to(dev).float() / 127.5 - 1).mean().item() * len(a[i:i + 64]) for i in range(0, len(a), 64)]
    return float(sum(vals) / len(a))


res, ref = {}, None
for key in NAMES:
    st, real, red, gen = strips(key)
    sel = list(range(2, 33, 2))
    if ref is None:
        ref = {"real": real, "fi": i3d_feats(real[:, sel]), "fd": dino_feats(real[:, 1:])}
        frz = real[:, :1].expand(-1, 33, -1, -1, -1).contiguous()
        res["Freeze"] = {"step": None, "FVD": frechet(i3d_feats(frz[:, sel]), ref["fi"]), "FD-DINO": frechet(dino_feats(frz[:, 1:]), ref["fd"]), "LPIPS": lpips(frz[:, 1:], real[:, 1:])}
        res["Decoded ground truth"] = {"step": None, "FVD": frechet(i3d_feats(red[:, sel]), ref["fi"]), "FD-DINO": frechet(dino_feats(red[:, 1:]), ref["fd"]), "LPIPS": lpips(red[:, 1:], real[:, 1:]), "note": f"{NAMES[key]} decoder"}
    res[NAMES[key]] = {"step": st, "FVD": frechet(i3d_feats(gen[:, sel]), ref["fi"]), "FD-DINO": frechet(dino_feats(gen[:, 1:]), ref["fd"]), "LPIPS": lpips(gen[:, 1:], ref["real"][:, 1:])}
    print(NAMES[key], {k: (round(v, 3) if isinstance(v, float) else v) for k, v in res[NAMES[key]].items()}, flush=True)
json.dump(res, open(f"{OUT}/video_metrics.json", "w"), indent=1)
lines = ["| Model | Step | FVD (lower better) | FD-DINO (lower better) | LPIPS (lower better) |", "|---|---|---|---|---|"]
for k, v in res.items():
    lines.append(f"| {k} | {v['step'] if v['step'] is not None else '-'} | {v['FVD']:.1f} | {v['FD-DINO']:.1f} | {v['LPIPS']:.3f} |")
lines.append("")
lines.append("25 overfit training clips, frames 1-32 (FVD on 16 frames at stride 2, I3D Kinetics-400 features; FD-DINO on DINOv3 CLS of all 800 frames; LPIPS VGG per frame). Small-sample FVD: indicative only.")
open(f"{OUT}/video_metrics.md", "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
