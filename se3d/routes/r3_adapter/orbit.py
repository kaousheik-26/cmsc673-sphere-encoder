"""
One photo -> full orbit with a per-object R3 adapter (frozen SE2 encoder/decoder).
Source = training view 0 of the object's render set. Targets = 24 cameras around
the object (azimuth every 15 deg, elevation 20, radius 1.5, SyncDreamer intrinsics),
normalised exactly like training (relative to the source, scale from all of the
object's training cameras). GT targets are rendered from the GSO mesh.
Outputs: <out>.json (per-view PSNR/SSIM/LPIPS), <out>.mp4 (GT | ours), <out>.png strip.
"""
import argparse
import json
import os.path as osp

import numpy as np
import torch

from se3d.data.render_gso import GSO_RAW
from se3d.eval.metrics import lpips, psnr, ssim
from se3d.geometry.cameras import orbit_w2c, syncdreamer_K
from se3d.geometry.render_mesh import Renderer, TexturedMesh
from se3d.routes.r3_adapter.data import load_rgba_white
from se3d.routes.r3_adapter.model import build_adapter
from se3d.se2.wrapper import SE2


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="/fs/nexus-scratch/vinayakg/se3d/data/overfit")
    p.add_argument("--object", required=True)
    p.add_argument("--adapter", required=True)
    p.add_argument("--alpha", type=float, default=10.0)
    p.add_argument("--elev", type=float, default=20.0)
    p.add_argument("--src_view", type=int, default=0)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    meta = json.load(open(osp.join(args.root, args.object, "cameras.json")))
    fr = meta["frames"]
    W_all = np.stack([np.array(f["w2c"], dtype=np.float64) for f in fr])
    T0 = np.linalg.inv(W_all[args.src_view])
    centres = np.stack([-(w @ T0)[:3, :3].T @ (w @ T0)[:3, 3] for w in W_all])
    s = 2.0 / np.abs(centres).max()  # same normalisation as training

    def rel(w):
        r = w @ T0
        r = r.copy()
        r[:3, 3] *= s
        return r

    K = syncdreamer_K(256)
    azs = np.arange(0, 360, 15.0)
    W_t = [orbit_w2c(a, args.elev, 1.5) for a in azs]
    se2 = SE2("large-fdlite-256")
    cfgp_ = osp.join(osp.dirname(args.adapter), "config.json")
    ca = json.load(open(cfgp_))["args"] if osp.exists(cfgp_) else {}
    net = build_adapter(ca).cuda().eval()
    net.load_state_dict(torch.load(args.adapter, map_location="cpu", weights_only=True))
    rgb, _ = load_rgba_white(osp.join(args.root, args.object, fr[args.src_view]["file"]))
    x_src = torch.tensor(rgb, device="cuda").permute(2, 0, 1)[None]
    Kt = torch.tensor(K, dtype=torch.float32, device="cuda")
    with torch.no_grad():
        tok = se2.encode_tokens(x_src * 2 - 1)
        Ks = torch.tensor(np.array(fr[args.src_view].get("K", meta.get("K"))), dtype=torch.float32, device="cuda")
        w_src = torch.tensor(rel(W_all[args.src_view]), dtype=torch.float32, device="cuda")
        preds = []
        for i in range(0, len(W_t), 8):
            wt = torch.tensor(np.stack([rel(w) for w in W_t[i:i + 8]]), dtype=torch.float32, device="cuda")
            T = wt.shape[0]
            pr = net(tok[None], Ks[None, None], w_src[None, None], Kt[None, None].expand(1, T, 3, 3), wt[None])[0].float()
            e = se2.sample_noise(1, torch.Generator(device="cuda").manual_seed(0)).expand(T, -1, -1)
            z = se2.spherify(pr)
            preds.append(se2.to01(se2.decode(se2.rotate(z, e, args.alpha), None, args.alpha)))
        pred = torch.cat(preds)
    rend = Renderer()
    mesh = TexturedMesh(f"{GSO_RAW}/{args.object}/meshes/model.obj", axis=np.eye(3))
    gt = torch.stack([rend.render(mesh, K, w, 256, 256)["rgb"].permute(2, 0, 1) for w in W_t])
    per = [{"az": float(a), "psnr": psnr(pred[i:i + 1], gt[i:i + 1]).item(), "ssim": ssim(pred[i:i + 1], gt[i:i + 1]).item(),
            "lpips": lpips(pred[i:i + 1], gt[i:i + 1]).item()} for i, a in enumerate(azs)]
    summ = {k: float(np.mean([r[k] for r in per])) for k in ("psnr", "ssim", "lpips")}
    json.dump({"object": args.object, "alpha": args.alpha, "elev": args.elev, "summary": summ, "per_view": per},
              open(args.out + ".json", "w"), indent=1)
    import imageio.v2 as iio
    from PIL import Image, ImageDraw
    frames = []
    for i, a in enumerate(azs):
        F = Image.new("RGB", (2 * 256 + 8, 256 + 28), "white")
        d = ImageDraw.Draw(F)
        F.paste(Image.fromarray((gt[i].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)), (0, 28))
        F.paste(Image.fromarray((pred[i].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)), (264, 28))
        d.text((6, 8), "true view", fill=(30, 30, 30))
        d.text((270, 8), "SE2 + camera adapter (from 1 photo)", fill=(30, 30, 30))
        frames.append(np.array(F))
    w = iio.get_writer(args.out + ".mp4", fps=6, codec="libx264", quality=8, macro_block_size=2, pixelformat="yuv420p")
    for f in frames:
        w.append_data(f)
    w.close()
    from torchvision.utils import save_image
    save_image(torch.cat([gt[::3], pred[::3]]), args.out + ".png", nrow=len(azs[::3]))
    print("ORBIT", json.dumps({k: round(v, 3) for k, v in summ.items()}))
    print("ORBIT_DONE")


if __name__ == "__main__":
    main()
