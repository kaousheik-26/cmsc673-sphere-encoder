"""One-clip overfit test on Animal Kingdom with the DECIDED big-run recipe (2026-11-29).

Clip: frame 0 + next 32 frames (8 fps) of one Animal Kingdom video, encoder latents from the AK cache shard.
Both modes predict all 32 frames jointly from frame 0 and use the same loss on the clean prediction y^:
    L = ||y^ - y||^2  +  lam * w * (L1 + LPIPS)(D(exp_z0(s*y^)), real frames)  +  mu * L_motion
  framenet: y^ = f(0, tau=1, z0),                       w = 1
  flow    : x-prediction, x_tau = (1-tau)*sigma*eps + tau*y (start = frame 0 + sigma*noise), y^ = f(x_tau, tau, z0),
            w = tau; sampling: 25 Euler steps with v = (y^ - x)/(1 - tau), (1 - tau) clamped at 0.05.
Pixel term on 16 of 32 frames (2 random per block of 4), decoded through the frozen SE2 decoder in chunks of 4 with
a detached-leaf trick (gradient identical to decoding all at once). L_motion = mean_k ||e_k - e_{k-1}||^2 with
e_k = s_k (y^_k - y_k) / mean(s), e_0 = 0.
"""
import argparse
import json
import math
import os
import os.path as osp
import sys
import time

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, osp.dirname(osp.abspath(__file__)))
from halfsphere.geometry import exp_map
from spherevideo.baselines import geo_deg
from spherevideo.frameflow import FrameFlow
from spherevideo.ucf101 import read_clip

p = argparse.ArgumentParser()
p.add_argument("--mode", default="framenet", choices=["framenet", "flow"])
p.add_argument("--video", default="AABGBPZC")
p.add_argument("--start_frame", type=int, default=0, help="skip this many frames at the video start (AK clips often open on the previous shot)")
p.add_argument("--shard", default="/fs/gamma-projects/audio/aryanvib/datasets/animal_kingdom/se2_base256_fps8/rank0")
p.add_argument("--videos_dir", default="/fs/gamma-projects/audio/aryanvib/datasets/animal_kingdom/dataset")
p.add_argument("--steps", type=int, default=3000)
p.add_argument("--bs", type=int, default=8)
p.add_argument("--lr", type=float, default=3e-4)
p.add_argument("--lam", type=float, default=0.3)
p.add_argument("--mu", type=float, default=1.0)
p.add_argument("--sigma", type=float, default=0.5)
p.add_argument("--pix_frames", type=int, default=16)
p.add_argument("--pix_rows", type=int, default=1)
p.add_argument("--chunk", type=int, default=4)
p.add_argument("--eval_every", type=int, default=250)
p.add_argument("--width", type=int, default=512)
p.add_argument("--depth", type=int, default=6)
p.add_argument("--heads", type=int, default=8)
p.add_argument("--bench", type=int, default=0, help="if >0: time this many training steps (after 3 warm-up) and exit")
p.add_argument("--viz_tag", default="")
p.add_argument("--out", required=True)
args = p.parse_args()
dev = torch.device("cuda")
torch.manual_seed(0)
torch.backends.cuda.matmul.allow_tf32 = True
T = 32

# ---------------------------------------------------------------- data: one AK clip
rec = next(json.loads(l) for l in open(osp.join(args.shard, "progress.jsonl")) if json.loads(l).get("video_id") == args.video)
_n = os.path.getsize(osp.join(args.shard, "latents.f16")) // (256 * 384 * 2)
mm = np.memmap(osp.join(args.shard, "latents.f16"), dtype=np.float16, mode="r", shape=(_n, 256, 384))  # file may still be growing
Z = torch.from_numpy(np.array(mm[rec["start"] + args.start_frame:rec["start"] + args.start_frame + T + 1])).float().to(dev)  # [33, 256, 384]
Z0, ZK = Z[:1], Z[None, 1:]  # [1,N,D], [1,T,N,D]
s_k = torch.deg2rad(geo_deg(Z0.expand(T, *Z0.shape[1:]), ZK[0])).cpu()  # this clip's own horizon scale
OUT = {"args": vars(args), "video": args.video, "s_k_deg": [round(math.degrees(v), 2) for v in s_k.tolist()]}
print(f"clip {args.video}: frames 0..32 of {rec['n_frames']}; s_k(deg) {[round(math.degrees(v), 1) for v in s_k[::4].tolist()]}", flush=True)

from halfsphere.backbone import SE2Backbone
from halfsphere.metrics import HalfLPIPS
bb = SE2Backbone.from_checkpoint("sphere2-dinov3-vits16plus-pretrain-lvd1689m-base-imagenet-256px-ucf1", ckpt_fname="ep0015.pth",
                                 dev_dir="workspace/decft", device=dev, compute_dtype=torch.float32)
bb.g.requires_grad_(False)
lp = HalfLPIPS(dev)
lp.fn.requires_grad_(False)
real = (read_clip(osp.join(args.videos_dir, f"{args.video}.mp4"), 8.0, bb.image_size, T + 1 + args.start_frame)[args.start_frame:].float() / 127.5 - 1).to(dev)  # [33,3,H,W]

# ---------------------------------------------------------------- model
ff = FrameFlow(s_k, aug_max=0.0, cond_drop=0.0, tau_mode="logit", noise_rho=0.9, cons_w=0.0, mode=args.mode,
               patch=1, width=args.width, depth=args.depth, heads=args.heads).to(dev)
_noise = ff.noise
ff.noise = lambda z0, T_, generator=None: _noise(z0, T_, generator) * args.sigma  # source = frame 0 + sigma * noise


class XPred(nn.Module):  # sampling wrapper: the net outputs the clean clip; v = (y^ - x) / (1 - tau)
    def __init__(self, net):
        super().__init__()
        self.inner = net

    def forward(self, x, tau, zc, sigma, drop=None):
        return (self.inner(x, tau, zc, sigma, drop).float() - x.float()) / (1 - tau.view(-1, 1, 1, 1).float()).clamp_min(0.05)


net = ff.net
opt = torch.optim.AdamW(net.parameters(), lr=args.lr, betas=(0.9, 0.99), weight_decay=0.0)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 100))
B = args.bs
z0b, zkb = Z0.expand(B, -1, -1), ZK.expand(B, -1, -1, -1)
y = ff.target(z0b, zkb).float()  # [B,T,N,D] unit-scale tangent targets
S = ff.s_k.view(1, T, 1, 1)
g = torch.Generator(device=dev).manual_seed(1)
blocks = torch.arange(T, device=dev).view(T // 4, 4)


def predict(train=True):
    """clean prediction y^ [B,T,N,D] and per-row pixel weight w [B]"""
    if args.mode == "framenet":
        return ff._regress(z0b, T).float(), torch.ones(B, device=dev)
    with torch.autocast("cuda", enabled=False):
        x0 = ff.noise(z0b, T, g)
        u = torch.randn(B, device=dev, generator=g)
        tau = torch.sigmoid(u)
        uni = torch.rand(B, device=dev, generator=g) < 0.15
        tau = torch.where(uni, torch.rand(B, device=dev, generator=g), tau)
        xt = (1 - tau.view(-1, 1, 1, 1)) * x0 + tau.view(-1, 1, 1, 1) * y
    yh = net(xt, tau, z0b, torch.zeros(B, device=dev), torch.zeros(B, dtype=torch.bool, device=dev)).float()
    return yh, tau


def train_step():
    with torch.autocast("cuda", dtype=torch.bfloat16):
        yh, w = predict()
    d = yh - y
    l_sph = d.square().mean()
    e = d * S / ff.s_k.mean()
    l_mot = torch.cat([e[:, :1], e[:, 1:] - e[:, :-1]], 1).square().mean()
    lat = l_sph + args.mu * l_mot
    # pixel term: 16 stratified frames on pix_rows rows, decoded in chunks through the frozen decoder
    R = args.pix_rows
    leaf = yh[:R].detach().requires_grad_(True)
    l1s, lps = 0.0, 0.0
    if args.lam > 0:
        ks = blocks[:, torch.randperm(4, device=dev, generator=g)[:max(1, args.pix_frames // (T // 4))]].flatten()  # 2 per block of 4
        n = R * ks.numel()
        for r in range(R):
            for i in range(0, ks.numel(), args.chunk):
                kk = ks[i:i + args.chunk]
                tan = ff._tan(Z0, leaf[r:r + 1, kk]) * ff.s_k[kk].view(1, -1, 1, 1)
                with torch.autocast("cuda", enabled=False):
                    zh = exp_map(Z0.expand(kk.numel(), -1, -1), tan[0])
                with bb.differentiable_attention():
                    xh = bb.decode(zh, 0.0).clamp(-1, 1)
                tgt = real[1:][kk]
                l1 = (xh - tgt).abs().mean()
                lpv = lp.fn(xh, tgt).mean()
                ((args.lam * w[r] * (l1 + lpv)) * kk.numel() / n).backward()
                l1s += float(l1) * kk.numel() / n
                lps += float(lpv) * kk.numel() / n
    opt.zero_grad(set_to_none=False) if False else None
    grads = [None, leaf.grad] if leaf.grad is not None else [None]
    outs = [lat, yh[:R]] if leaf.grad is not None else [lat]
    torch.autograd.backward(outs, grads)
    gn = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
    opt.step()
    opt.zero_grad(set_to_none=True)
    sched.step()
    return float(l_sph), float(l_mot), l1s, lps, float(gn)


@torch.no_grad()
def sample(seed):
    gg = torch.Generator(device=dev).manual_seed(seed)
    if args.mode == "framenet":
        return ff.sample(Z0, T).float()[0]
    ff.net = XPred(net)
    try:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = ff.sample(Z0, T, steps=25, guidance=1.0, temp=1.0, generator=gg).float()[0]
    finally:
        ff.net = net
    return out


dec = lambda z: torch.cat([bb.decode(z[i:i + 16], 0.0) for i in range(0, z.shape[0], 16)]).float().clamp(-1, 1)


@torch.no_grad()
def evaluate():
    net.eval()
    zs = [sample(1234), sample(99)] if args.mode == "flow" else [sample(0)]
    net.train()
    e = [geo_deg(z, ZK[0]) for z in zs]
    r = {"geo_mean": float(sum(x.mean() for x in e) / len(e)), "geo_k1": float(sum(x[0] for x in e) / len(e)),
         "geo_k32": float(sum(x[-1] for x in e) / len(e))}
    if len(zs) > 1:
        r["spread"] = float(geo_deg(zs[0], zs[1]).mean())
    r["lpips_real"] = float(lp.full(dec(zs[0]), real[1:]).mean())
    return r, zs


if args.bench:
    nparam = sum(q.numel() for q in net.parameters())
    for _ in range(3):
        train_step()
    torch.cuda.synchronize(); tb = time.time()
    for _ in range(args.bench):
        train_step()
    torch.cuda.synchronize(); dt = (time.time() - tb) / args.bench
    print(f"BENCH params {nparam/1e6:.1f}M bs {args.bs} pix_rows {args.pix_rows} pix_frames {args.pix_frames}: {dt:.3f} s/step, peak {torch.cuda.max_memory_allocated()/2**30:.1f} GiB", flush=True)
    raise SystemExit
curve, t0 = [], time.time()
OUT["curve"] = curve
r, _ = evaluate()
curve.append({"step": 0} | r)
print(f"[AK {args.mode}] step 0 | {json.dumps({k: round(v, 3) for k, v in r.items()})}", flush=True)
acc = np.zeros(5)
for step in range(1, args.steps + 1):
    acc += np.array(train_step())
    if step % args.eval_every == 0 or step == args.steps:
        r, zs = evaluate()
        n = args.eval_every
        rec_ = {"step": step, "sphere": acc[0] / n, "motion": acc[1] / n, "l1": acc[2] / n, "lpips_train": acc[3] / n, "gnorm": acc[4] / n,
                "elapsed_s": round(time.time() - t0)} | r
        curve.append(rec_)
        acc[:] = 0
        print(f"[AK {args.mode}] step {step} | sphere {rec_['sphere']:.4f} motion {rec_['motion']:.4f} L1 {rec_['l1']:.4f} LPIPS-train {rec_['lpips_train']:.4f} | "
              f"geo {r['geo_mean']:.2f} (k1 {r['geo_k1']:.2f} k32 {r['geo_k32']:.2f})" + (f" spread {r['spread']:.2f}" if "spread" in r else "")
              + f" | sampled LPIPS vs real {r['lpips_real']:.4f} | {rec_['elapsed_s']} s", flush=True)
        json.dump(OUT, open(args.out, "w"), indent=1)

with torch.no_grad():
    d_t = dec(ZK[0])
    OUT["decoded"] = {"target_vs_real_ceiling": float(lp.full(d_t, real[1:]).mean()),
                      "pred_vs_decoded_target": float(lp.full(dec(zs[0]), d_t).mean()), "pred_vs_real": float(lp.full(dec(zs[0]), real[1:]).mean())}
print("decoded", json.dumps(OUT["decoded"]), flush=True)
if args.viz_tag:
    from overfit_viz import save_viz
    save_viz(args.viz_tag, Z0, ZK, [z[None] for z in zs], bb, real[None, 1:], meta={"mode": args.mode, "video": args.video, "final": curve[-1], "decoded": OUT["decoded"]})
json.dump(OUT, open(args.out, "w"), indent=1)
print("done", round(time.time() - t0), "s", flush=True)
