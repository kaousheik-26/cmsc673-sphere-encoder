"""Build a latent-SEARCH cache for UCF-101 clips: per-frame latents found by optimising the SE2 decoder's reconstruction
(LPIPS + L1) instead of taking the encoder's output. Same on-disk layout as the encoder cache (same rows/offsets), so
LatentStore and every trainer/eval script work unchanged with --cache pointing here.

Modes
  chain   (the earlier probe's method) frame 0: init = encoder latent, no anchor; frame t>0: init = anchor = searched t-1.
  smooth  init = anchor = temporally smoothed encoder path (spherified Gaussian average over +-W frames); every frame
          searched independently, anchored with weight --mu (keeps the path smooth and stops drift).

  srun ... python 04_video_generation/scripts/ucf101_search.py --mode smooth --out workspace/ucf101_cache/search_smooth --rank 0 --world 4
  python 04_video_generation/scripts/ucf101_search.py --merge --out ...   (after all ranks finish)
"""
import argparse
import json
import os
import os.path as osp
import time

import numpy as np
import torch

from halfsphere.backbone import SE2Backbone
from halfsphere.geometry import f as sph, angle_deg
from halfsphere.metrics import HalfLPIPS
from spherevideo.predict import search
from spherevideo.ucf101 import read_clip, load_class_cache

p = argparse.ArgumentParser()
p.add_argument("--mode", choices=["chain", "smooth"], default="smooth")
p.add_argument("--enc_cache", default="workspace/ucf101_cache/fps8_imagenet256")
p.add_argument("--out", required=True)
p.add_argument("--cls", default="HorseRiding")
p.add_argument("--root", default="workspace/datasets/ucf101")
p.add_argument("--steps", type=int, default=60)
p.add_argument("--steps0", type=int, default=150, help="chain: steps for frame 0")
p.add_argument("--lr", type=float, default=1e-2)
p.add_argument("--mu", type=float, default=1.0)
p.add_argument("--sigma", type=float, default=1.5, help="smooth: Gaussian sigma in frames")
p.add_argument("--bs", type=int, default=48)
p.add_argument("--rank", type=int, default=0)
p.add_argument("--world", type=int, default=1)
p.add_argument("--only_clips", type=str, default="", help="comma list of clip indices (pilot)")
p.add_argument("--max_frames", type=int, default=0, help="pilot: cap frames per clip")
p.add_argument("--static", type=int, default=0, help="pilot control: replace every frame by frame 0")
p.add_argument("--dec_job", default="sphere2-dinov3-vits16plus-pretrain-lvd1689m-base-imagenet-256px-ucf1")
p.add_argument("--dec_ckpt", default="ep0015.pth")
p.add_argument("--dec_dev_dir", default="workspace/decft")
p.add_argument("--merge", action="store_true")
args = p.parse_args()


def smooth_path(z, sigma):
    """z [L,N,D] on the sphere -> spherified Gaussian-weighted average over neighbours (truncated at the ends)."""
    L = z.shape[0]
    W = int(np.ceil(2.5 * sigma))
    t = torch.arange(L, device=z.device).float()
    w = torch.exp(-0.5 * ((t[:, None] - t[None]) / sigma) ** 2) * ((t[:, None] - t[None]).abs() <= W)
    w = w / w.sum(1, keepdim=True)
    return sph(torch.einsum("ij,jnd->ind", w, z.float()))


def main_worker():
    dev = torch.device("cuda")
    mm, idx = load_class_cache(args.enc_cache, args.cls)
    Z = torch.from_numpy(np.array(mm, dtype=np.float16))
    bb = SE2Backbone.from_checkpoint(args.dec_job, ckpt_fname=args.dec_ckpt, dev_dir=args.dec_dev_dir, device=dev, compute_dtype=torch.bfloat16)
    lp = HalfLPIPS(dev)
    seqs = []  # (clip index, view, start row, length)
    for ci, c in enumerate(idx["clips"]):
        for v, st in enumerate(c["starts"]):
            seqs.append((ci, v, st, c["length"]))
    if args.only_clips:
        keep = {int(x) for x in args.only_clips.split(",")}
        seqs = [s for s in seqs if s[0] in keep and s[1] == 0]
    seqs = seqs[args.rank::args.world]
    os.makedirs(args.out, exist_ok=True)
    part = osp.join(args.out, f"part{args.rank:02d}.pt")
    done = torch.load(part) if osp.exists(part) else {}
    stats = []
    t0 = time.time()
    for b in range(0, len(seqs), args.bs):
        batch = [s for s in seqs[b:b + args.bs] if (s[0], s[1]) not in done]
        if not batch:
            continue
        X, E = [], []
        for ci, v, st, ln in batch:
            L = min(ln, args.max_frames) if args.max_frames else ln
            x = read_clip(osp.join(args.root, "UCF-101", idx["clips"][ci]["rel"]), idx["fps"], bb.image_size, ln)[:L]
            x = x.flip(-1) if v else x
            e = Z[st:st + L]
            if args.static:
                x, e = x[:1].expand(L, *x.shape[1:]), e[:1].expand(L, *e.shape[1:])
            X.append(x)
            E.append(e)
        Ls = [x.shape[0] for x in X]
        out = [torch.empty((n, *Z.shape[1:]), dtype=torch.float16) for n in Ls]
        lps = [torch.empty(n) for n in Ls]
        if args.mode == "chain":
            prev = [None] * len(batch)
            for t in range(max(Ls)):
                act = [i for i, n in enumerate(Ls) if n > t]
                xt = torch.stack([X[i][t] for i in act]).to(dev).float() / 127.5 - 1
                if t == 0:
                    zi = torch.stack([E[i][0] for i in act]).to(dev).float()
                    zs, ls = search(bb, xt, zi, lp, steps=args.steps0, lr=args.lr, mu=0.0)
                else:
                    zi = torch.stack([prev[i] for i in act]).to(dev).float()
                    zs, ls = search(bb, xt, zi, lp, steps=args.steps, lr=args.lr, mu=args.mu)
                for j, i in enumerate(act):
                    prev[i] = zs[j]
                    out[i][t] = zs[j].half().cpu()
                    lps[i][t] = ls[j].cpu()
        else:
            S = [smooth_path(e.to(dev), args.sigma) for e in E]
            flat = [(i, t) for i, n in enumerate(Ls) for t in range(n)]
            for k in range(0, len(flat), args.bs):
                ch = flat[k:k + args.bs]
                xt = torch.stack([X[i][t] for i, t in ch]).to(dev).float() / 127.5 - 1
                zi = torch.stack([S[i][t] for i, t in ch]).float()
                zs, ls = search(bb, xt, zi, lp, steps=args.steps, lr=args.lr, mu=args.mu, z_anchor=zi)
                for j, (i, t) in enumerate(ch):
                    out[i][t] = zs[j].half().cpu()
                    lps[i][t] = ls[j].cpu()
        for i, (ci, v, st, ln) in enumerate(batch):
            done[(ci, v)] = {"z": out[i], "lpips": lps[i]}
            z = out[i].float()
            e = E[i].float()
            st_ = {"clip": ci, "view": v, "len": Ls[i], "lpips": float(lps[i].mean()),
                   "step": float(angle_deg(z[:-1], z[1:]).mean()) if Ls[i] > 1 else 0.0,
                   "enc_step": float(angle_deg(e[:-1], e[1:]).mean()) if Ls[i] > 1 else 0.0,
                   "from_enc": float(angle_deg(z, e).mean()), "drift": float(angle_deg(z[:1].expand_as(z), z)[-1])}
            if Ls[i] > 2:
                from spherevideo.predict import turning_deg
                st_["turn"] = float(turning_deg(z).mean())
                st_["enc_turn"] = float(turning_deg(e).mean())
            stats.append(st_)
        torch.save(done, part + ".tmp")
        os.replace(part + ".tmp", part)
        print(f"rank {args.rank}: {len(done)}/{len(seqs)} seqs, {time.time() - t0:.0f}s; last lpips {stats[-1]['lpips']:.3f} step {stats[-1]['step']:.2f} "
              f"(enc {stats[-1]['enc_step']:.2f}) turn {stats[-1].get('turn', 0):.1f} (enc {stats[-1].get('enc_turn', 0):.1f})", flush=True)
    json.dump(stats, open(osp.join(args.out, f"stats{args.rank:02d}.json"), "w"))
    if stats:
        keys = [k for k in stats[0] if k not in ("clip", "view", "len")]
        print("MEAN", {k: round(float(np.mean([s[k] for s in stats if k in s])), 3) for k in keys}, flush=True)


def merge():
    mm, idx = load_class_cache(args.enc_cache, args.cls)
    d = osp.join(args.out, args.cls)
    os.makedirs(d, exist_ok=True)
    out = np.lib.format.open_memmap if False else None
    arr = np.memmap(osp.join(d, "latents.f16.tmp"), dtype=np.float16, mode="w+", shape=mm.shape)
    filled = np.zeros(mm.shape[0], dtype=bool)
    for part in sorted(f for f in os.listdir(args.out) if f.startswith("part") and f.endswith(".pt")):
        for (ci, v), r in torch.load(osp.join(args.out, part)).items():
            st = idx["clips"][ci]["starts"][v]
            n = r["z"].shape[0]
            arr[st:st + n] = r["z"].numpy()
            filled[st:st + n] = True
    assert filled.all(), f"{(~filled).sum()} rows missing"
    arr.flush()
    os.replace(osp.join(d, "latents.f16.tmp"), osp.join(d, "latents.f16"))
    meta = dict(idx) | {"search": {"mode": args.mode, "steps": args.steps, "mu": args.mu, "sigma": args.sigma, "decoder": args.dec_job + "/" + args.dec_ckpt}}
    json.dump(meta, open(osp.join(d, "index.json"), "w"))
    print("merged", mm.shape)


if __name__ == "__main__":
    merge() if args.merge else main_worker()
