"""Memory / throughput benchmark for the big-run FrameFlow-ST config (design doc gates G2/G3).

Random latents on the sphere, real FrameFlow loss + AdamW step, bf16 autocast. Per-GPU batch sizes x {no ckpt, ckpt}.
"""
import argparse
import time

import torch
import torch.utils.checkpoint as cp

from halfsphere.geometry import f as spherify
from spherevideo import frameflow as F

p = argparse.ArgumentParser()
p.add_argument("--width", type=int, default=1024)
p.add_argument("--depth", type=int, default=8)
p.add_argument("--heads", type=int, default=16)
p.add_argument("--T", type=int, default=32)
p.add_argument("--bs", type=int, nargs="+", default=[2, 4, 8])
p.add_argument("--steps", type=int, default=20)
args = p.parse_args()

orig = F.STBlock.forward


def ckpt_forward(self, h, c):
    return cp.checkpoint(orig, self, h, c, use_reentrant=False)


dev = torch.device("cuda")
for use_ckpt in (False, True):
    F.STBlock.forward = ckpt_forward if use_ckpt else orig
    for bs in args.bs:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        ff = F.FrameFlow(torch.full((args.T,), 0.3), noise_rho=0.9, cons_w=4.0, patch=1, width=args.width, depth=args.depth, heads=args.heads, dropout=0.1).to(dev)
        opt = torch.optim.AdamW(ff.parameters(), lr=1e-4)
        n = sum(q.numel() for q in ff.parameters())
        try:
            z0 = spherify(torch.randn(bs, 256, 384, device=dev))
            zk = spherify(torch.randn(bs, args.T, 256, 384, device=dev))
            m = torch.ones(bs, args.T, device=dev, dtype=torch.bool)
            for i in range(args.steps + 3):
                if i == 3:
                    torch.cuda.synchronize(); t0 = time.time()
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = ff(z0, zk, m).mean()
                loss.backward()
                opt.step(); opt.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            dt = (time.time() - t0) / args.steps
            print(f"params {n / 1e6:.1f}M ckpt {int(use_ckpt)} bs {bs}: {dt:.3f} s/step ({1 / dt:.2f} it/s, {bs / dt:.1f} clips/s), peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)
        except torch.cuda.OutOfMemoryError:
            print(f"params {n / 1e6:.1f}M ckpt {int(use_ckpt)} bs {bs}: OOM", flush=True)
        del ff, opt
F.STBlock.forward = orig
