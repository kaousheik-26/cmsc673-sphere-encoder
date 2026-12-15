"""Diagnostics for a FrameFlow-Joint checkpoint: guidance sweep (single + best-of-4 LPIPS, motion ratio) on fixed val/train
windows, plus a labelled mp4 (rows = windows; columns real | decoded truth | sample seed 0 | sample seed 1).
python diag_joint.py <ckpt> <out_dir> [n_windows] [guidances comma]"""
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
from spherevideo.frameflow_joint import FrameFlowJoint

ck_path, out = ARGV[1], ARGV[2]
nw = int(ARGV[3]) if len(ARGV) > 3 else 16
gs = [float(x) for x in ARGV[4].split(",")] if len(ARGV) > 4 else [1.0, 1.5, 2.5]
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
from ak_frames import load_window
res = {}
rows = []
for split in os.environ.get("SPLITS", "val,train").split(","):
    wins = W[split][::max(1, len(W[split]) // nw)][:nw]
    for g in gs:
        acc = np.zeros(5)
        for wi, w in enumerate(wins):
            z = tj.window_latents(lat, w).to(dev).float()
            real = load_window(w["video_id"], w["f0"], range(a["T"] + 1), root=a["frames_dir"]).to(dev).float() / 127.5 - 1
            Ls, xs = [], []
            for s in range(4):
                zs = net.sample(z[:1], steps=30, guidance=g, rho=a["rho"], generator=torch.Generator(device=dev).manual_seed(1_000_003 * s + wi))[0]
                x = dec(zs)
                xs.append(x)
                Ls.append(float(lp.full(x, real[1:]).mean()))
                if s == 0:
                    gm = float(tj.geo_deg(torch.cat([z[:1], zs[:-1]]), zs).mean())
            rm = float(tj.geo_deg(z[:-1], z[1:]).mean())
            x0 = dec(z[:1])
            acc += [Ls[0], min(Ls), float(lp.full(x0.expand(a["T"], -1, -1, -1), real[1:]).mean()), gm, rm]
            if split == os.environ.get("VIDEO_SPLIT", "val") and g == gs[0] and wi < 6:
                rows.append(torch.cat([real, dec(z), torch.cat([x0, xs[0]]), torch.cat([x0, xs[1]])], dim=3).cpu())
        acc /= len(wins)
        res[f"{split}_g{g}"] = {"lpips": acc[0], "best4": acc[1], "freeze": acc[2], "motion_ratio": acc[3] / acc[4]}
        print(split, "guidance", g, {k: round(v, 4) for k, v in res[f"{split}_g{g}"].items()}, flush=True)
json.dump(res, open(osp.join(out, "sweep.json"), "w"), indent=1)
VS = os.environ.get("VIDEO_SPLIT", "val")
v = torch.cat(rows, dim=2)  # [17,3,H*rows,4W]
fr = ((v.permute(0, 2, 3, 1).numpy() + 1) * 127.5).clip(0, 255).astype(np.uint8)
h, w_ = fr.shape[1:3]
ff = "/fs/nexus-projects/brain_project/miniconda3/envs/sphere2/bin/ffmpeg"
subprocess.run([ff, "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w_}x{h}", "-r", "4", "-i", "-",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", osp.join(out, f"{VS}_samples.mp4")], input=fr.tobytes(), check=True)
print("wrote", osp.join(out, f"{VS}_samples.mp4"))
