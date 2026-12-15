"""Autoregressive (z_{n-1} -> z_n) overfit test on ONE HorseRiding training clip (window start 0, encoder latents).

Model: FrameFlow with T = 1 (a single next frame, tangent at the previous frame, s = mean 1-step angle of the clip),
mode framenet (deterministic regression) or flow (flow matching, velocity prediction). Training pairs: (z_k, z_{k+1}),
k = 0..31, all 32 pairs every step (batch = the 32 pairs). Evaluation every 250 steps:
  (a) teacher-forced one-step error (input = TRUE z_{k-1});
  (b) free-running rollout error (input = its own previous output, starting from z_0) per horizon.
End: decoded LPIPS of the rollout vs decoded targets and vs real frames, plus sample videos/paths (--viz_tag).
"""
import argparse
import json
import math
import os
import os.path as osp
import sys
import time

import torch

sys.path.insert(0, osp.dirname(osp.abspath(__file__)))
from spherevideo.baselines import geo_deg
from spherevideo.frameflow import FrameFlow
from spherevideo.ucf101 import LatentStore, read_clip

p = argparse.ArgumentParser()
p.add_argument("--mode", default="framenet", choices=["framenet", "flow"])
p.add_argument("--clip", type=int, default=0, help="index into the train clips with >= 33 frames (0 = same clip as overfit_tiny N=1)")
p.add_argument("--steps", type=int, default=3000)
p.add_argument("--lr", type=float, default=3e-4)
p.add_argument("--eval_every", type=int, default=250)
p.add_argument("--viz_tag", default="")
p.add_argument("--out", required=True)
args = p.parse_args()
dev = torch.device("cuda")
torch.manual_seed(0)
T = 32
OUT = {"args": vars(args)}

enc = LatentStore("workspace/ucf101_cache/fps8_imagenet256", ["HorseRiding"], "workspace/datasets/ucf101", device=dev)
rows = [r for r in enc.views("train", False).tolist() if r[1] >= T + 1]
sel = rows[:: max(1, len(rows) // 4)][:4][args.clip]
st, rel = sel[0], enc.meta[sel[3]]["rel"]
Z = enc.Z[st:st + T + 1].float().clone()  # [33, 256, 384]
del enc
torch.cuda.empty_cache()
s1 = float(torch.deg2rad(geo_deg(Z[:-1], Z[1:])).mean())
OUT.update({"clip": rel, "s1_deg": math.degrees(s1)})
print(f"clip {rel}; mean 1-step angle {math.degrees(s1):.2f} deg", flush=True)

ff = FrameFlow(torch.tensor([s1]), aug_max=0.0, cond_drop=0.0, tau_mode="logit", noise_rho=0.0, cons_w=0.0, mode=args.mode,
               patch=1, width=512, depth=6, heads=8).to(dev)
opt = torch.optim.AdamW(ff.parameters(), lr=args.lr, betas=(0.9, 0.99), weight_decay=0.0)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 100))
X, Y = Z[:-1], Z[1:, None]  # inputs z_k, targets z_{k+1} as [32, 1, N, D]
mask = torch.ones(T, 1, dtype=torch.bool, device=dev)


@torch.no_grad()
def evaluate(seed=1234):
    ff.eval()
    g = torch.Generator(device=dev).manual_seed(seed)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        tf = ff.sample(X, 1, steps=25, generator=g).float()[:, 0]  # teacher forced: [32, N, D]
        roll = ff.rollout(Z[:1], T, steps=25, generator=g).float()[0]  # free running from z_0: [32, N, D]
    ff.train()
    e_tf = geo_deg(tf, Z[1:])
    e_roll = geo_deg(roll, Z[1:])
    return {"teacher_forced_mean": float(e_tf.mean()), "rollout_mean": float(e_roll.mean()), "rollout_k1": float(e_roll[0]),
            "rollout_k8": float(e_roll[7]), "rollout_k32": float(e_roll[-1])}, roll


curve = []
OUT["curve"] = curve
t0 = time.time()
ev, _ = evaluate()
curve.append({"step": 0} | ev)
print(f"[AR {args.mode}] step 0 tf {ev['teacher_forced_mean']:.3f} roll {ev['rollout_mean']:.3f} (k1 {ev['rollout_k1']:.2f} k32 {ev['rollout_k32']:.2f})", flush=True)
lsum = 0.0
for step in range(1, args.steps + 1):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss = ff(X, Y, mask).mean()
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(ff.parameters(), 1.0)
    opt.step()
    sched.step()
    lsum += loss.item()
    if step % args.eval_every == 0:
        ev, roll = evaluate()
        curve.append({"step": step, "loss": lsum / args.eval_every} | ev)
        lsum = 0.0
        print(f"[AR {args.mode}] step {step} loss {curve[-1]['loss']:.5f} | teacher-forced {ev['teacher_forced_mean']:.3f} | rollout mean {ev['rollout_mean']:.3f} "
              f"k1 {ev['rollout_k1']:.2f} k8 {ev['rollout_k8']:.2f} k32 {ev['rollout_k32']:.2f} | {round(time.time() - t0)} s", flush=True)
        json.dump(OUT, open(args.out, "w"), indent=1)

from halfsphere.backbone import SE2Backbone
from halfsphere.metrics import HalfLPIPS
bb = SE2Backbone.from_checkpoint("sphere2-dinov3-vits16plus-pretrain-lvd1689m-base-imagenet-256px-ucf1", ckpt_fname="ep0015.pth", dev_dir="workspace/decft",
                                 device=dev, compute_dtype=torch.float32)
lp = HalfLPIPS(dev)
real = (read_clip(osp.join("workspace/datasets/ucf101", "UCF-101", rel), 8.0, bb.image_size, T + 1).float() / 127.5 - 1).to(dev)[1:]
rolls = [evaluate(seed=s)[1] for s in (1234, 99)]
with torch.no_grad():
    dec = lambda z: torch.cat([bb.decode(z[i:i + 32], 0.0) for i in range(0, z.shape[0], 32)]).float().clamp(-1, 1)
    d_t, d_r = dec(Z[1:]), dec(rolls[0])
    OUT["decoded"] = {"target_vs_real_ceiling": float(lp.full(d_t, real).mean()), "rollout_vs_decoded_target": float(lp.full(d_r, d_t).mean()),
                      "rollout_vs_real": float(lp.full(d_r, real).mean())}
print("decoded", json.dumps(OUT["decoded"]), flush=True)
if args.viz_tag:
    from overfit_viz import save_viz
    save_viz(args.viz_tag, Z[:1], Z[None, 1:], [r[None] for r in rolls], bb, real[None],
             meta={"mode": f"AR {args.mode}", "N": 1, "targets": "enc", "steps": args.steps, "final": curve[-1], "decoded": OUT["decoded"]})
json.dump(OUT, open(args.out, "w"), indent=1)
print("done", round(time.time() - t0), "s", flush=True)
