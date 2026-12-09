"""Per-window failure-mode diagnostics for a FrameFlow-Joint checkpoint (guidance 1.5, 4 seeds).
For each window: per-frame LPIPS of seed 0 and of the per-window best seed, standing-still LPIPS, decoded-truth LPIPS,
real / generated latent motion (z0->zk angle per frame), pixel motion, seed spread per frame, and a sharpness proxy
(mean |Laplacian| of decoded frames vs truth). Writes <out>.json (one record per window) for binning.
python failure_modes.py <ckpt> <split> <n_windows> <out.json>"""
import json
import os
import os.path as osp
import sys

import numpy as np
import torch
import torch.nn.functional as F

REPO = "/fs/gamma-projects/audio/aryanvib/cmsc673-sphere-encoder"
sys.path.insert(0, REPO)
sys.path.insert(0, osp.join(REPO, "scripts"))
os.chdir(REPO)
sys.argv, ARGV = [sys.argv[0], "--out", "/tmp/unused"], sys.argv
import train_ak_joint as tj
from ak_frames import load_window
from spherevideo.frameflow_joint import FrameFlowJoint

ck_path, split, nw, out = ARGV[1], ARGV[2], int(ARGV[3]), ARGV[4]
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
lap = torch.tensor([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=torch.float32, device=dev).view(1, 1, 3, 3)
sharp = lambda x: float(F.conv2d(x.mean(1, keepdim=True), lap).abs().mean())
lat = tj.Lat()
wins = W[split][::max(1, len(W[split]) // nw)][:nw]
recs = []
T = a["T"]
with torch.no_grad():
    for wi, w in enumerate(wins):
        z = tj.window_latents(lat, w).to(dev).float()
        real = load_window(w["video_id"], w["f0"], range(T + 1), root=a["frames_dir"]).to(dev).float() / 127.5 - 1
        xt, x0 = dec(z[1:]), dec(z[:1])
        ss = [net.sample(z[:1], steps=30, guidance=1.5, rho=a["rho"], generator=torch.Generator(device=dev).manual_seed(1_000_003 * s + wi))[0] for s in range(4)]
        xs = [dec(q) for q in ss]
        Lk = [lp.full(x, real[1:]).cpu().numpy() for x in xs]
        bi = int(np.argmin([l.mean() for l in Lk]))
        r = {"video_id": w["video_id"], "f0": w["f0"], "identity": w["identity"],
             "lpips_k": Lk[0].tolist(), "best_k": Lk[bi].tolist(),
             "freeze_k": lp.full(x0.expand(T, -1, -1, -1), real[1:]).cpu().numpy().tolist(),
             "truth_k": lp.full(xt, real[1:]).cpu().numpy().tolist(),
             "real_z0k": tj.geo_deg(z[:1].expand(T, -1, -1), z[1:]).cpu().numpy().tolist(),
             "gen_z0k": tj.geo_deg(z[:1].expand(T, -1, -1), ss[0]).cpu().numpy().tolist(),
             "best_err_k": tj.geo_deg(ss[bi], z[1:]).cpu().numpy().tolist(),
             "spread_k": torch.stack([tj.geo_deg(ss[i], ss[j]) for i in range(4) for j in range(i + 1, 4)]).mean(0).cpu().numpy().tolist(),
             "pix_motion": float((real[1:] - real[:1]).abs().mean() / 2), "gen_pix_motion": float((xs[0] - x0).abs().mean() / 2),
             "sharp_real": sharp(real[1:]), "sharp_truth": sharp(xt), "sharp_gen": sharp(xs[0])}
        recs.append(r)
        print(wi, w["video_id"], round(float(Lk[0].mean()), 3), round(float(np.mean(r["freeze_k"])), 3), round(r["pix_motion"], 3), flush=True)
json.dump({"ckpt": ck_path, "split": split, "records": recs}, open(out, "w"))
print("wrote", out)
