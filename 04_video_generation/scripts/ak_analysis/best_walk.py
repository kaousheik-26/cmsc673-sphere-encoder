"""Find train windows where the joint model does best and render them.
Samples N fixed train windows x 4 seeds (guidance 1.5), keeps the best seed per window, ranks windows by how far that
sample beats standing still (freeze LPIPS - sample LPIPS), writes best_train.mp4 (rows = top windows; columns
real | best sample | standing still) and best_train.json.
python best_train.py <ckpt> <out_dir> [n_windows] [top]"""
import json
import os
import os.path as osp
import subprocess
import sys

import numpy as np
import torch

REPO = "/fs/gamma-projects/audio/aryanvib/cmsc673-sphere-encoder"
sys.path.insert(0, REPO)
sys.path.insert(0, osp.join(REPO, "scripts"))
os.chdir(REPO)
sys.argv, ARGV = [sys.argv[0], "--out", "/tmp/unused"], sys.argv
import train_ak_joint as tj
from ak_frames import load_window
from spherevideo.frameflow_joint import FrameFlowJoint

ck_path, out = ARGV[1], ARGV[2]
nw = int(ARGV[3]) if len(ARGV) > 3 else 96
top = int(ARGV[4]) if len(ARGV) > 4 else 6
os.makedirs(out, exist_ok=True)
dev = torch.device("cuda")
ck = torch.load(ck_path, map_location="cpu", weights_only=False)
a = ck["args"]
net = FrameFlowJoint(T=a["T"], width=a["width"], depth=a["depth"], heads=a["heads"]).to(dev).eval()
net.load_state_dict({k: v.float() for k, v in ck["net"].items()})
for k, v in a.items():
    setattr(tj.args, k, v)
W = tj.load_windows()
from halfsphere.backbone import SE2Backbone
from halfsphere.metrics import HalfLPIPS
bb = SE2Backbone.from_checkpoint(a["dec_job"], ckpt_fname=a["dec_ckpt"], dev_dir=a["dec_dev_dir"], device=dev, compute_dtype=torch.bfloat16)
bb.g.encoder = None
bb.g.decoder.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in torch.load(a["dec_state"], map_location="cpu", weights_only=False)["dec"].items()})
bb.g.requires_grad_(False).eval()
lp = HalfLPIPS(dev)
dec = lambda z: torch.cat([bb.decode(z[i:i + 17], 0.0) for i in range(0, z.shape[0], 17)]).float().clamp(-1, 1)
lat = tj.Lat()
SPLIT = os.environ.get("SPLIT", "train")
keys = [l.rstrip("\n").split("\t") for l in open(os.environ["KEYS"]) if l.startswith(SPLIT + "\t")]
spc = {k[1]: k[2] for k in keys}
idx = {w["video_id"]: w for w in W[SPLIT] if w["f0"] == 0}
wins = [idx[k[1]] for k in keys if k[1] in idx][:nw]
recs = []
with torch.no_grad():
    for wi, w in enumerate(wins):
        z = tj.window_latents(lat, w).to(dev).float()
        real = load_window(w["video_id"], w["f0"], range(a["T"] + 1), root=a["frames_dir"]).to(dev).float() / 127.5 - 1
        x0 = dec(z[:1])
        fz = float(lp.full(x0.expand(a["T"], -1, -1, -1), real[1:]).mean())
        best = None
        for s in range(4):
            zs = net.sample(z[:1], steps=30, guidance=1.5, rho=a["rho"], generator=torch.Generator(device=dev).manual_seed(1_000_003 * s + wi))[0]
            x = dec(zs)
            L = float(lp.full(x, real[1:]).mean())
            if best is None or L < best[0]:
                best = (L, x.cpu())
        recs.append({"wi": wi, "video_id": w["video_id"], "f0": w["f0"], "lpips": best[0], "freeze": fz, "gain": fz - best[0],
                     "species": spc[w["video_id"]], "real_motion": float((real[1:] - real[:1]).abs().mean() / 2), "x": best[1], "real": real.cpu(), "x0": x0.cpu()})
        print(wi, w["video_id"], round(best[0], 3), round(fz, 3), flush=True)
sel = sorted(recs, key=lambda r: -r["gain"])[:top]
json.dump({"n": len(recs), "mean_best4": float(np.mean([r["lpips"] for r in recs])), "mean_freeze": float(np.mean([r["freeze"] for r in recs])),
           "top": [{k: r[k] for k in ("video_id", "species", "f0", "lpips", "freeze", "gain", "real_motion")} for r in sel]}, open(osp.join(out, "best_walk.json"), "w"), indent=1)
T = a["T"]
rows = [torch.cat([r["real"], torch.cat([r["x0"], r["x"]]), r["x0"].expand(T + 1, -1, -1, -1)], dim=3) for r in sel]
v = torch.cat(rows, dim=2)
fr = ((v.permute(0, 2, 3, 1).numpy() + 1) * 127.5).clip(0, 255).astype(np.uint8)
h, w_ = fr.shape[1:3]
ff = "/fs/nexus-projects/brain_project/miniconda3/envs/sphere2/bin/ffmpeg"
subprocess.run([ff, "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w_}x{h}", "-r", "4", "-i", "-",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", osp.join(out, "best_walk.mp4")], input=fr.tobytes(), check=True)
print("wrote", osp.join(out, "best_walk.mp4"), [(r["video_id"], round(r["lpips"], 3), round(r["freeze"], 3)) for r in sel])
