"""Big-run trainer on Animal Kingdom: FrameNet-ST vs FrameFlow-ST with the DECIDED recipe (2026-11-29 revision).

Both models are the same ClipFlowNet (spherevideo/frameflow.py) and predict all 32 future frames jointly from frame 0;
they differ ONLY in --model. The loss is on the clean prediction y^ (x-prediction for the flow):

    L = ||y^ - y||^2  +  lam * w * (L1 + LPIPS)(D(exp_z0(s * y^)), real frames)  +  mu * L_motion
      y_k      = log_z0(z_k) / s_k (encoder latents of the actual frames, z0 = encoder latent of window frame 0)
      L_motion = mean_k ||e_k - e_{k-1}||^2,  e_k = s_k (y^_k - y_k) / mean(s), e_0 = 0
      framenet : y^ = f(0, tau=1, z0), w = 1, no condition dropout
      flow     : x_tau = (1-tau) x0 + tau y, x0 = sigma * (rho=0.9 frame-correlated tangent noise) (= frame 0 + noise),
                 tau ~ 85% logit-normal + 15% U[0,1], y^ = f(x_tau, tau, z0), w = tau, cond_drop 0.1 (CFG);
                 sampling: 25 Euler steps, v = (y^ - x) / (1 - tau), (1 - tau) clamped >= 0.05.
The pixel term covers 16 of the 32 frames of EVERY clip (2 random per block of 4, drawn in the data workers), decoded
through the frozen SE2 decoder in chunks: the net output is detached into a leaf, each chunk's pixel loss is
back-propagated into leaf.grad, then one backward of  lat + <y^, leaf.grad>  runs through the network (gradient
identical to decoding everything at once; the decoder is never wrapped in DDP, so one DDP backward per micro-batch).
Logic follows scripts/review/overfit_ak.py (the working single-clip implementation).

Data: AK latent cache (fp16 rank{r}/latents.f16 [N,256,384]); a window = rows offset..offset+32 (33 frames). Real
frames from the JPEG cache <frames_dir>/<VIDEO_ID>/<frame:05d>.jpg (frame = index in the video's stored block), falling
back to decoding the mp4 with spherevideo.ucf101.read_clip (same 8 fps / bicubic / centre-crop path as the encoder).

Validation (EMA, every --eval_every): val windows (chunk_idx 0 of val videos) -> decoded LPIPS vs real frames, pixel
flicker, pixel motion ratio vs real, FD-DINOv3 (same features / Frechet as eval_frameflow --feat_fd), plus the FREEZE
baseline (decoded z0 x32) and the decoded-truth ceiling once. Selection: lowest LPIPS / freeze-LPIPS among evals with
pixel motion >= 0.5 x real (evals below the floor rank after all others), ties (within --tie_tol) broken by FD-DINO.
Top --keep_top fp16 EMA checkpoints are kept (ckpt/top/), plus fp16 EMA at --keep_steps (ckpt/keep_step_*.pt) and final.
Resumable state (net, EMA, AdamW, LR schedule, step, per-rank RNG streams, data position) every --ckpt_minutes, written
atomically (tmp + os.replace); the last two are kept (state.pt, state_prev.pt; resume falls back to prev if the latest
is unreadable). The data stream resumes exactly by position (epoch permutations are a pure function of --seed). Save +
exit on SIGTERM/SIGUSR1, <out>/SAVE|STOP, --max_minutes, or --stop_margin_min before the allocation end (--stop_at, else
$SLURM_JOB_ID's end time from squeue). Clean windows only by default (--drop_jump 1, train and val).

  torchrun --standalone --nproc_per_node 4 04_video_generation/scripts/train_ak.py --model flow --out workspace/runs/ak/ff_st
"""
import argparse
import csv
import hashlib
import json
import logging
import math
import os
import os.path as osp
import signal
import sys
import time
import zlib
from contextlib import nullcontext

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

sys.path.insert(0, osp.dirname(osp.dirname(osp.abspath(__file__))))
from halfsphere.geometry import exp_map  # noqa: E402
from spherevideo.baselines import geo_deg  # noqa: E402
from spherevideo.frameflow import FrameFlow, XPred  # noqa: E402

AK = "/fs/gamma-projects/audio/aryanvib/datasets/animal_kingdom"
p = argparse.ArgumentParser()
p.add_argument("--out", required=True)
p.add_argument("--model", default="flow", choices=["flow", "framenet"])
# data
p.add_argument("--latent_dir", default=f"{AK}/se2_base256_fps8")
p.add_argument("--manifest", default="", help="'' = latent_dir/manifest_final.csv if present, else manifest_cuts.csv, else manifest.csv")
p.add_argument("--split_col", default="split")
p.add_argument("--temp_split", type=int, default=0, help="SMOKE TESTS ONLY: ignore --split_col and use md5(video_id) %% 100 < "
               "--temp_val_pct -> val, rest train (on manifest_cuts.csv). Real runs: manifest_final.csv + its split column")
p.add_argument("--temp_val_pct", type=int, default=3)
p.add_argument("--drop_jump", type=int, default=1, help="1 (default, user decision 2026-11-29) = clean windows only: drop has_jump == 1 "
               "windows from train AND val. has_jump comes from the manifest, or (if it has no such column, e.g. manifest_final.csv) "
               "is looked up by (video_id, chunk_idx) in --cuts_manifest")
p.add_argument("--cuts_manifest", default="", help="'' = latent_dir/manifest_cuts.csv")
p.add_argument("--frames_dir", default=f"{AK}/frames256_fps8")
p.add_argument("--videos_dir", default=f"{AK}/dataset")
p.add_argument("--workers", type=int, default=2, help="DataLoader workers per rank")
p.add_argument("--T", type=int, default=32)
# network (identical for both models)
p.add_argument("--patch", type=int, default=1)
p.add_argument("--width", type=int, default=1024)
p.add_argument("--depth", type=int, default=8, help="(spatial, temporal) block pairs")
p.add_argument("--heads", type=int, default=16)
p.add_argument("--dropout", type=float, default=0.1)
p.add_argument("--grad_ckpt", type=int, default=4, help="activation checkpointing on the first N STBlocks (0 = off; -1 = all). "
               "4 = needed for batch 4 + pixel term on 48 GB (no ckpt: OOM; 4: 41.7 GiB peak on A6000)")
# loss
p.add_argument("--lam", type=float, default=0.3, help="pixel (L1 + LPIPS) weight")
p.add_argument("--mu", type=float, default=1.0, help="motion (frame-step error) weight")
p.add_argument("--pix_frames", type=int, default=16, help="frames per clip in the pixel term (stratified: pix_frames/8 per block of 4)")
p.add_argument("--pix_chunk", type=int, default=16, help="frames per decoder chunk in the pixel term (memory only; gradient identical)")
p.add_argument("--pix_bf16", type=int, default=1, help="decoder + LPIPS in bf16 autocast (0 = fp32, as in overfit_ak.py)")
p.add_argument("--dec_attn", default="native", choices=["manual", "native"], help="decoder attention in the pixel term: manual = "
               "bb.differentiable_attention() (as overfit_ak.py); native = the checkpoint's sdpa_fp32 kernels (also differentiable)")
p.add_argument("--sk_windows", type=int, default=2048, help="train windows (deterministic subset) used to estimate s_k")
# flow only
p.add_argument("--sigma", type=float, default=0.5, help="source x0 = sigma * correlated noise (frame 0 + sigma * noise)")
p.add_argument("--noise_rho", type=float, default=0.9)
p.add_argument("--tau_uniform_frac", type=float, default=0.15)
p.add_argument("--cond_drop", type=float, default=0.1, help="flow only (framenet: always 0)")
p.add_argument("--clamp", type=float, default=0.05, help="sampling: (1 - tau) clamped at this")
# optimisation
p.add_argument("--batch_size", type=int, default=4, help="per GPU per micro-step")
p.add_argument("--grad_accum", type=int, default=2)
p.add_argument("--lr", type=float, default=1.5e-4)
p.add_argument("--min_lr_frac", type=float, default=0.1)
p.add_argument("--weight_decay", type=float, default=0.05)
p.add_argument("--warmup", type=int, default=1000)
p.add_argument("--steps", type=int, default=18000)
p.add_argument("--ema", type=float, default=0.9995)
p.add_argument("--clip", type=float, default=1.0)
p.add_argument("--seed", type=int, default=0, help="same seed => both models see the same windows / pixel frames in the same order")
# validation / checkpoints
p.add_argument("--eval_every", type=int, default=2000)
p.add_argument("--val_max", type=int, default=0, help="cap on val windows (deterministic stride); 0 = all")
p.add_argument("--val_bs", type=int, default=4)
p.add_argument("--val_steps", type=int, default=25)
p.add_argument("--val_guidance", type=float, default=1.0)
p.add_argument("--val_temp", type=float, default=1.0)
p.add_argument("--motion_floor", type=float, default=0.5)
p.add_argument("--tie_tol", type=float, default=0.002, help="relative-LPIPS differences below this are ties (broken by FD-DINO)")
p.add_argument("--fd", type=int, default=1, help="FD-DINOv3 at validation")
p.add_argument("--keep_top", type=int, default=2)
p.add_argument("--keep_prev_state", type=int, default=1, help="1 = keep state_prev.pt as a backup of the last full state; 0 = latest state only")
p.add_argument("--ckpt_minutes", type=float, default=10.0)
p.add_argument("--sync_every", type=int, default=10)
p.add_argument("--log_every", type=int, default=10)
p.add_argument("--max_minutes", type=float, default=0)
p.add_argument("--stop_at", type=int, default=0, help="unix time the allocation ends (babysitter passes it); 0 = read $SLURM_JOB_ID's end via squeue")
p.add_argument("--stop_margin_min", type=float, default=10.0, help="save + exit this many minutes before --stop_at")
p.add_argument("--keep_steps", type=int, nargs="*", default=[12000], help="always keep an fp16 EMA checkpoint at these steps (plus final)")
# frozen SE2 decoder (same as overfit_ak.py)
p.add_argument("--dec_job", default="sphere2-dinov3-vits16plus-pretrain-lvd1689m-base-imagenet-256px-ucf1")
p.add_argument("--dec_ckpt", default="ep0015.pth")
p.add_argument("--dec_dev_dir", default="workspace/decft")
args = p.parse_args()

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
log = logging.getLogger("ak")
FLAGS = {"save": False, "stop": False}
FLOW = args.model == "flow"


def on_signal(sig, frame):
    FLAGS["save"] = True
    FLAGS["stop"] = FLAGS["stop"] or sig == signal.SIGTERM


def slurm_end_time():
    """Unix end time of the SLURM allocation this process runs in ($SLURM_JOB_ID), 0 if unknown."""
    jid = os.environ.get("SLURM_JOB_ID")
    if not jid:
        return 0
    import datetime
    import subprocess
    try:
        e = subprocess.run(["squeue", "-j", jid, "-h", "-o", "%e"], capture_output=True, text=True, timeout=30).stdout.strip()
        return int(datetime.datetime.fromisoformat(e).timestamp())
    except Exception:
        return 0


def lr_at(s):
    if s < args.warmup:
        return (s + 1) / args.warmup
    u = min(1.0, (s - args.warmup) / max(1, args.steps - args.warmup))
    return args.min_lr_frac + (1 - args.min_lr_frac) * 0.5 * (1 + math.cos(math.pi * u))


# ============================================================================================================ data
def load_windows():
    """(train rows, val rows, info). Rows are dicts with video_id, shard, offset (abs row), f0 (frame index in block)."""
    man = args.manifest
    if not man:
        for name in ("manifest_final.csv", "manifest_cuts.csv", "manifest.csv"):
            if osp.exists(osp.join(args.latent_dir, name)):
                man = osp.join(args.latent_dir, name)
                break
    rows = list(csv.DictReader(open(man)))
    starts = {}
    for r in sorted({r["shard"] for r in rows}):
        for v in json.load(open(osp.join(args.latent_dir, r, "index.json")))["videos"]:
            starts[v["video_id"]] = v["start"]
    temp = bool(args.temp_split)
    if not temp and all(not (r.get(args.split_col) or "").strip() for r in rows):
        raise SystemExit(f"'{args.split_col}' is empty in {man}: use manifest_final.csv, or --temp_split 1 for smoke tests only")
    for r in rows:
        r["offset"], r["chunk_idx"], r["n_frames"] = int(r["offset"]), int(r["chunk_idx"]), int(r["n_frames"])
        r["f0"] = r["offset"] - starts[r["video_id"]]
        if temp:  # TEMPORARY deterministic video-level split (smoke tests only)
            r["_split"] = "val" if int(hashlib.md5(r["video_id"].encode()).hexdigest(), 16) % 100 < args.temp_val_pct else "train"
        else:
            r["_split"] = r[args.split_col].strip().lower()
    rows = [r for r in rows if r["_split"] in ("train", "val")]  # test windows are never touched by the trainer
    assert all(r["n_frames"] >= args.T + 1 for r in rows)
    cuts_src = man
    if args.drop_jump and "has_jump" not in rows[0]:
        cuts_src = args.cuts_manifest or osp.join(args.latent_dir, "manifest_cuts.csv")
        hj = {(c["video_id"], int(c["chunk_idx"])): c["has_jump"] for c in csv.DictReader(open(cuts_src))}
        miss = [r for r in rows if (r["video_id"], r["chunk_idx"]) not in hj]
        assert not miss, f"{len(miss)} windows of {man} missing from {cuts_src} (e.g. {miss[0]['video_id']} {miss[0]['chunk_idx']})"
        for r in rows:
            r["has_jump"] = hj[(r["video_id"], r["chunk_idx"])]
    if args.drop_jump:
        bad = [r for r in rows if str(r.get("has_jump", "")).strip() not in ("0", "1")]
        assert not bad, f"{len(bad)} windows without a 0/1 has_jump in {cuts_src}"
    jump = lambda r: str(r.get("has_jump", "0")).strip() == "1"
    n_val_all = sum(r["_split"] == "val" and r["chunk_idx"] == 0 for r in rows)
    train = [r for r in rows if r["_split"] == "train" and not (args.drop_jump and jump(r))]
    val = [r for r in rows if r["_split"] == "val" and r["chunk_idx"] == 0 and not (args.drop_jump and jump(r))]
    n_val_clean = len(val)
    val.sort(key=lambda r: r["video_id"])
    if args.val_max:
        val = val[::max(1, len(val) // args.val_max)][:args.val_max]
    vt = {r["video_id"] for r in train} & {r["video_id"] for r in val}
    assert not vt, f"{len(vt)} videos in both train and val"
    info = {"manifest": man, "temporary_split": temp, "n_train": len(train), "n_val": len(val),
            "n_train_videos": len({r["video_id"] for r in train}), "n_rows": len(rows),
            "drop_jump": args.drop_jump, "has_jump_from": cuts_src if args.drop_jump else "",
            "train_dropped_jump": sum(jump(r) for r in rows if r["_split"] == "train") if args.drop_jump else 0,
            "val_window0_all": n_val_all, "val_window0_clean": n_val_clean, "val_used": len(val)}
    return train, val, info


class AKWindows(torch.utils.data.Dataset):
    """Item = (row index, rng seed). Returns z [33,256,384] fp16; pixels uint8 [P,3,256,256] of the frames `ks`
    (horizons 1..32 -> ks in 0..31; val: all 33 frames incl. frame 0, ks = 0..31); ks [P] int64; row index."""

    def __init__(self, rows, mode, T):
        self.rows, self.mode, self.T = rows, mode, T  # mode: train | val | latents
        self.mm = {}

    def __len__(self):
        return len(self.rows)

    def _lat(self, r):
        if r["shard"] not in self.mm:
            path = osp.join(args.latent_dir, r["shard"], "latents.f16")
            n = osp.getsize(path) // (256 * 384 * 2)
            self.mm[r["shard"]] = np.memmap(path, dtype=np.float16, mode="r", shape=(n, 256, 384))
        return torch.from_numpy(np.array(self.mm[r["shard"]][r["offset"]:r["offset"] + self.T + 1]))

    def _frames(self, r, fidx):
        """uint8 [len(fidx),3,256,256] of stored frames f0 + fidx (JPEG cache via scripts/ak_frames.py, else mp4 decode)."""
        try:
            from ak_frames import load_window
            return load_window(r["video_id"], r["f0"], fidx, root=args.frames_dir)
        except Exception:  # missing / partially written cache: decode the video (exact encoder path)
            self.n_fallback = getattr(self, "n_fallback", 0) + 1
            from spherevideo.ucf101 import read_clip
            clip = read_clip(osp.join(args.videos_dir, f"{r['video_id']}.mp4"), 8.0, 256, r["f0"] + int(max(fidx)) + 1)
            return clip[[r["f0"] + int(i) for i in fidx]]

    def __getitem__(self, item):
        i, seed = item
        r = self.rows[i]
        z = self._lat(r)
        if self.mode == "latents":
            return z, i
        if self.mode == "val":
            return z, self._frames(r, range(self.T + 1)), i
        g = np.random.default_rng(seed)
        per = max(1, args.pix_frames // (self.T // 4))
        ks = np.sort(np.concatenate([4 * b + g.permutation(4)[:per] for b in range(self.T // 4)]))  # 2 random per block of 4
        return z, self._frames(r, ks + 1), torch.from_numpy(ks), i


class InfiniteSampler(torch.utils.data.Sampler):
    """Infinite (index, seed) stream: per epoch a fresh permutation of all train windows, this rank takes perm[rank::world].
    Identical for both models given the same --seed / world / resume point."""

    def __init__(self, n, rank, world, seed, start=0):
        self.n, self.rank, self.world, self.seed, self.start = n, rank, world, seed, start  # start = items already consumed

    def __iter__(self):
        e, skip = 0, self.start
        while True:
            g = torch.Generator().manual_seed(self.seed * 1000 + e)  # epoch e is a pure function of (seed, e)
            perm = torch.randperm(self.n, generator=g)
            seeds = torch.randint(0, 2**31 - 1, (self.n,), generator=g)
            perm, seeds = perm[self.rank::self.world].tolist(), seeds[self.rank::self.world].tolist()
            if skip >= len(perm):
                skip -= len(perm)
                e += 1
                continue
            for i, s in zip(perm[skip:], seeds[skip:]):
                yield i, s
            skip, e = 0, e + 1


class ListSampler(torch.utils.data.Sampler):
    def __init__(self, idx):
        self.idx = idx

    def __iter__(self):
        return iter([(i, 0) for i in self.idx])

    def __len__(self):
        return len(self.idx)


def loader(ds, sampler, bs, workers, persistent=False):
    return torch.utils.data.DataLoader(ds, batch_size=bs, sampler=sampler, num_workers=workers, pin_memory=True,
                                       persistent_workers=persistent and workers > 0, prefetch_factor=4 if workers else None,
                                       worker_init_fn=lambda _: torch.set_num_threads(1))


@torch.no_grad()
def horizon_scale(train, T, rank, world, dev):
    """s_k (rad) = mean angle(encoder z0, encoder z_k) over a deterministic subset of train windows (sharded over ranks)."""
    g = torch.Generator().manual_seed(12345)
    sub = torch.randperm(len(train), generator=g)[:args.sk_windows].tolist()
    acc = torch.zeros(2, T, device=dev, dtype=torch.float64)
    dl = loader(AKWindows(train, "latents", T), ListSampler(sub[rank::world]), 16, args.workers)
    for z, _ in dl:
        z = z.to(dev).float()
        B = z.shape[0]
        a = torch.deg2rad(geo_deg(z[:, :1].expand(-1, T, -1, -1).flatten(0, 1), z[:, 1:].flatten(0, 1))).view(B, T)
        acc[0] += a.sum(0).double()
        acc[1] += B
    if world > 1:
        dist.all_reduce(acc)
    return (acc[0] / acc[1]).float().cpu()


# ============================================================================================================ eval
def frechet(a, b):  # same as eval_frameflow.frechet
    from scipy import linalg
    mu1, mu2 = a.mean(0), b.mean(0)
    s1, s2 = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    cs, _ = linalg.sqrtm(s1 @ s2, disp=False)
    return float(((mu1 - mu2) ** 2).sum() + np.trace(s1 + s2 - 2 * cs.real))


class DinoFeats:  # DINOv3 CLS of decoded frames, exactly as eval_frameflow --feat_fd (local weights only)
    def __init__(self, dev):
        from transformers import AutoModel
        self.m = AutoModel.from_pretrained("facebook/dinov3-vits16plus-pretrain-lvd1689m", local_files_only=True).to(dev).eval().requires_grad_(False)
        self.mu = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
        self.sd = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)

    @torch.no_grad()
    def __call__(self, x):  # [F,3,H,W] in [-1,1] -> [F,384] float32 (cpu)
        x = F.interpolate((x + 1) / 2, size=224, mode="bicubic", align_corners=False).clamp(0, 1)
        x = (x - self.mu) / self.sd
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return self.m(pixel_values=x).last_hidden_state[:, 0].float().cpu()


def sample_clip(ff, z0, seeds, T):
    """EMA model -> [B,T,N,D] frames on the sphere. Flow: per-window generators (same noise every eval / both models)."""
    if not FLOW:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return ff.sample(z0, T).float()
    gens = [torch.Generator(device=z0.device).manual_seed(int(s)) for s in seeds]
    x0 = args.sigma * ff.noise(z0, T, gens)
    net = ff.net
    ff.net = XPred(net, args.clamp)
    try:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return ff.sample(z0, T, steps=args.val_steps, guidance=args.val_guidance, x0=x0, temp=args.val_temp).float()
    finally:
        ff.net = net


@torch.no_grad()
def evaluate(ff, val, bb, lp, dino, T, rank, world, dev, need_base):
    """Decoded val metrics (sums all-reduced; DINO features gathered on every rank). need_base: also freeze + truth."""
    ff.eval()
    dec = lambda z: torch.cat([bb.decode(z[i:i + 33], 0.0) for i in range(0, z.shape[0], 33)]).float().clamp(-1, 1)
    keys = ["lpips", "flick", "move", "real_move", "real_flick", "n", "freeze_lpips", "truth_lpips"]
    acc = dict.fromkeys(keys, 0.0)
    acc_k = torch.zeros(3, T, device=dev, dtype=torch.float64)  # lpips_k, move_k, real_move_k
    fe = {"gen": [], "real": [], "freeze": []}
    idx = list(range(rank, len(val), world))
    dl = loader(AKWindows(val, "val", T), ListSampler(idx), args.val_bs, min(args.workers, 2))
    pix_move = lambda x: (x[1:T + 1] - x[:1]).abs().mean(dim=(1, 2, 3)) / 2  # [T]
    for z, fr, ii in dl:
        z = z.to(dev).float()
        real = fr.to(dev).float() / 127.5 - 1  # [B,33,3,H,W]
        z0 = z[:, 0]
        seeds = [zlib.crc32(val[int(i)]["video_id"].encode()) for i in ii]
        zh = sample_clip(ff, z0, seeds, T)
        for b in range(z.shape[0]):
            x = dec(torch.cat([z0[b:b + 1], zh[b]]))  # decoded frame 0 + 32 generated
            L = lp.full(x[1:], real[b, 1:])
            acc["lpips"] += float(L.mean())
            acc_k[0] += L.double()
            mv, rmv = pix_move(x), pix_move(real[b])
            acc_k[1] += mv.double()
            acc_k[2] += rmv.double()
            acc["flick"] += float((x[1:] - x[:-1]).abs().mean() / 2)
            acc["real_flick"] += float((real[b, 1:] - real[b, :-1]).abs().mean() / 2)
            acc["n"] += 1
            if dino is not None:
                fe["gen"].append(dino(x[1:]))
                fe["real"].append(dino(real[b, 1:]))
            if need_base:
                x0 = x[:1].expand(T, -1, -1, -1)
                acc["freeze_lpips"] += float(lp.full(x0, real[b, 1:]).mean())
                acc["truth_lpips"] += float(lp.full(dec(z[b, 1:]), real[b, 1:]).mean())
                if dino is not None:
                    fe["freeze"].append(dino(x[:1]).expand(T, -1))
    t = torch.tensor([acc[k] for k in keys], device=dev, dtype=torch.float64)
    if world > 1:
        dist.all_reduce(t)
        dist.all_reduce(acc_k)
    acc = dict(zip(keys, t.tolist()))
    n = max(acc["n"], 1)
    r = {"lpips": acc["lpips"] / n, "pix_flicker": acc["flick"] / n, "real_pix_flicker": acc["real_flick"] / n,
         "pix_move_ratio": float(acc_k[1].sum() / acc_k[2].sum().clamp_min(1e-12)),
         "lpips_k": [round(float(v) / n, 4) for v in acc_k[0]], "windows": int(acc["n"])}
    if need_base:
        r["freeze_lpips"], r["truth_lpips"] = acc["freeze_lpips"] / n, acc["truth_lpips"] / n
    if dino is not None:
        cat = lambda L: torch.cat(L).numpy() if L else np.zeros((0, 384), np.float32)
        loc = {k: cat(v) for k, v in fe.items()}
        if world > 1:
            allf = [None] * world
            dist.all_gather_object(allf, loc)
            loc = {k: np.concatenate([a[k] for a in allf]) for k in loc}
        r["fd_dino"] = frechet(loc["gen"], loc["real"])
        if need_base:
            r["freeze_fd_dino"] = frechet(loc["freeze"], loc["real"])
            h = len(loc["real"]) // (2 * T) * T  # split-half real-vs-real floor (by window)
            R = loc["real"].reshape(-1, T, 384)
            r["real_halves_fd_dino"] = frechet(R[0::2].reshape(-1, 384), R[1::2].reshape(-1, 384)) if h else float("nan")
    ff.train()
    return r


def sel_key(v, tol):
    """sort key: (below motion floor, relative LPIPS bucket, FD-DINO). Lower is better."""
    return (int(v["pix_move_ratio"] < args.motion_floor), round(v["lpips_rel"] / tol), v.get("fd_dino", 0.0))


# ============================================================================================================ main
def main():
    world = int(os.environ.get("WORLD_SIZE", 1))
    rank = int(os.environ.get("RANK", 0))
    local = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local)
    dev = torch.device("cuda", local)
    if world > 1:
        dist.init_process_group("nccl", device_id=dev)
    main_proc = rank == 0
    if not main_proc:
        log.setLevel(logging.WARNING)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGUSR1, on_signal)
    os.makedirs(osp.join(args.out, "ckpt", "top"), exist_ok=True)
    T = args.T

    train, val, dinfo = load_windows()
    if dinfo["temporary_split"]:
        log.warning(f"TEMPORARY SPLIT: '{args.split_col}' is empty in {dinfo['manifest']}; using md5(video_id) %% 100 < "
                    f"{args.temp_val_pct} -> val. Smoke tests only, NOT the official split.")
    log.info(f"data {json.dumps(dinfo)}")

    sp, sp_prev = osp.join(args.out, "state.pt"), osp.join(args.out, "state_prev.pt")
    state = None
    for cand in (sp, sp_prev):  # latest state; the previous one if the latest is unreadable
        if osp.exists(cand):
            try:
                state = torch.load(cand, map_location=dev, weights_only=False)
                log.info(f"loading {cand}")
                break
            except Exception as ex:
                log.warning(f"could not load {cand}: {ex!r}")
    stop_at = args.stop_at or slurm_end_time()
    if stop_at:
        log.info(f"graceful stop at {time.strftime('%F %T', time.localtime(stop_at - 60 * args.stop_margin_min))} "
                 f"({args.stop_margin_min:g} min before {time.strftime('%F %T', time.localtime(stop_at))})")
    if state is not None:
        s_k = state["s_k"]
    else:
        t0 = time.time()
        s_k = horizon_scale(train, T, rank, world, dev)
        log.info(f"s_k from {min(args.sk_windows, len(train))} train windows in {time.time() - t0:.0f} s")
    log.info(f"s_k(deg) {[round(math.degrees(v), 2) for v in s_k[::4].tolist()]} .. {math.degrees(s_k[-1]):.2f}")

    def build(dropout):
        return FrameFlow(s_k, aug_max=0.0, cond_drop=args.cond_drop if FLOW else 0.0, tau_mode="logit", noise_rho=args.noise_rho,
                         cons_w=0.0, mode=args.model, tau_uniform_frac=args.tau_uniform_frac, grad_ckpt=args.grad_ckpt != 0,
                         patch=args.patch, width=args.width, depth=args.depth, heads=args.heads, dropout=dropout)
    ff = build(args.dropout).to(dev)
    if args.grad_ckpt > 0:
        ff.net.ckpt_n = args.grad_ckpt
    net = ff.net
    ema = build(0.0).to(dev).requires_grad_(False)
    ema.load_state_dict(ff.state_dict())
    decay, no_decay = [], []
    for n_, p_ in net.named_parameters():
        (decay if p_.ndim >= 2 and "pos" not in n_ and "null" not in n_ else no_decay).append(p_)
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": args.weight_decay}, {"params": no_decay, "weight_decay": 0.0}],
                            lr=args.lr, betas=(0.9, 0.99), fused=True)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    step, top, resumes, base = 0, [], 0, None
    if state is not None:
        ff.load_state_dict(state["net"]); ema.load_state_dict(state["ema"]); opt.load_state_dict(state["opt"]); sched.load_state_dict(state["sched"])
        step, top, resumes, base = state["step"], state["top"], state.get("resumes", 0) + 1, state.get("base")
    val_fp = hashlib.md5(json.dumps([(r["video_id"], r["chunk_idx"]) for r in val]).encode()).hexdigest()
    if base is not None and base.get("val_fp") != val_fp:
        log.warning("val window set changed since the saved state: freeze / truth baselines recomputed at the next eval")
        base = None
        log.info(f"resumed at step {step} (resume #{resumes})")
    rng = state.get("rng") if state is not None else None
    if rng is not None and len(rng) != world:
        log.warning(f"state saved with world {len(rng)}, now {world}: RNG streams re-seeded (data order still resumes by position)")
        rng = None
    del state
    nparam = sum(q.numel() for q in net.parameters())
    if main_proc:
        json.dump(vars(args) | {"world": world, "s_k": s_k.tolist(), "params": nparam, "data": dinfo}, open(osp.join(args.out, "args.json"), "w"), indent=1)
        log.info(f"{'FrameFlow-ST (x-pred)' if FLOW else 'FrameNet-ST'} p{args.patch} w{args.width} d{args.depth}x2 h{args.heads}: {nparam / 1e6:.1f}M params; "
                 f"global batch {args.batch_size * world * args.grad_accum}; step {step}/{args.steps}")

    # frozen decoder + LPIPS (never in DDP); DINOv3 for FD at val
    from halfsphere.backbone import SE2Backbone
    from halfsphere.metrics import HalfLPIPS
    bb = SE2Backbone.from_checkpoint(args.dec_job, ckpt_fname=args.dec_ckpt, dev_dir=args.dec_dev_dir, device=dev,
                                     compute_dtype=torch.bfloat16 if args.pix_bf16 else torch.float32)
    bb.g.requires_grad_(False)
    if args.dec_attn == "manual":  # manual fp32 attention in the decoder (as overfit_ak.py), kept on for the whole run
        bb_attn = bb.differentiable_attention()
        bb_attn.__enter__()
    bb.g.encoder = None  # only the decoder is used (frees GPU memory)
    lp = HalfLPIPS(dev)
    lp.fn.requires_grad_(False)
    dino = DinoFeats(dev) if args.fd else None

    model = net
    if world > 1:
        model = torch.nn.parallel.DistributedDataParallel(net, device_ids=[local], broadcast_buffers=False)
    # data: exact continuation by position (items this rank consumed = step * grad_accum * batch_size), independent of prefetch
    consumed = step * args.grad_accum * args.batch_size
    data = iter(loader(AKWindows(train, "train", T), InfiniteSampler(len(train), rank, world, args.seed, consumed),
                       args.batch_size, args.workers, persistent=True))
    g = torch.Generator(device=dev).manual_seed(args.seed * 1000003 + rank * 7919)  # noise / tau / cond-drop stream
    if rng is not None:  # restore this rank's streams: g, CUDA default (dropout), CPU
        g.set_state(rng[rank]["g"].cpu())  # (torch.load(map_location=cuda) moved the ByteTensors)
        torch.cuda.set_rng_state(rng[rank]["cuda"].cpu(), dev)
        torch.set_rng_state(rng[rank]["cpu"].cpu())
        log.info("RNG state restored")
    elif step:
        g.manual_seed(args.seed * 1000003 + rank * 7919 + 104729 * step)
    S = ff.s_k.view(1, T, 1, 1)
    smean = ff.s_k.mean()
    pix_ctx = (lambda: torch.autocast("cuda", dtype=torch.bfloat16)) if args.pix_bf16 else (lambda: torch.autocast("cuda", enabled=False))

    def micro_step(sync):
        """one micro-batch: forward, chunked pixel term, one backward through the net. Returns loss parts (floats)."""
        tw = time.time()
        z, fr, ks, _ = next(data)
        tdata = time.time() - tw
        z = z.to(dev, non_blocking=True).float()
        fr = fr.to(dev, non_blocking=True)
        ks = ks.to(dev, non_blocking=True)
        B = z.shape[0]
        z0, zk = z[:, 0], z[:, 1:]
        y = ff.target(z0, zk).float()
        sig = torch.zeros(B, device=dev)
        with (model.no_sync() if world > 1 and not sync else nullcontext()):
            if FLOW:
                x0 = args.sigma * ff.noise(z0, T, g)
                tau = torch.sigmoid(torch.randn(B, device=dev, generator=g))
                uni = torch.rand(B, device=dev, generator=g) < args.tau_uniform_frac
                tau = torch.where(uni, torch.rand(B, device=dev, generator=g), tau)
                xt = (1 - tau.view(-1, 1, 1, 1)) * x0 + tau.view(-1, 1, 1, 1) * y
                drop = torch.rand(B, device=dev, generator=g) < args.cond_drop
                w = tau
            else:
                xt, tau = torch.zeros_like(y), torch.ones(B, device=dev)
                drop = torch.zeros(B, dtype=torch.bool, device=dev)
                w = torch.ones(B, device=dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                yh = model(xt, tau, z0, sig, drop).float()
            d = yh - y
            l_sph = d.square().mean()
            e = d * S / smean
            l_mot = torch.cat([e[:, :1], e[:, 1:] - e[:, :-1]], 1).square().mean()
            lat = l_sph + args.mu * l_mot
            # pixel term: every clip, its P stratified frames, decoded in chunks into leaf.grad
            leaf = yh.detach().requires_grad_(True)
            P = ks.shape[1]
            rr = torch.arange(B, device=dev).repeat_interleave(P)
            kk, jj = ks.flatten(), torch.arange(P, device=dev).repeat(B)
            n = rr.numel()
            l1s = lps = pws = 0.0
            tp = time.time()
            if args.lam > 0:
                for i in range(0, n, args.pix_chunk):
                    r_, k_, j_ = rr[i:i + args.pix_chunk], kk[i:i + args.pix_chunk], jj[i:i + args.pix_chunk]
                    base_ = z0[r_]
                    tan = ff._tan(base_, leaf[r_, k_][:, None])[:, 0] * ff.s_k[k_].view(-1, 1, 1)
                    zh = exp_map(base_, tan)
                    with pix_ctx():
                        xh = bb.decode(zh, 0.0).float().clamp(-1, 1)
                        tgt = fr[r_, j_].float() / 127.5 - 1
                        l1 = (xh - tgt).abs().mean(dim=(1, 2, 3))
                        lpv = lp.fn(xh, tgt).view(-1).float()
                    pw = (w[r_] * (l1 + lpv)).sum() / n
                    (args.lam * pw).backward()
                    pws += float(pw.detach())
                    l1s += float(l1.detach().sum()) / n
                    lps += float(lpv.detach().sum()) / n
            tpix = time.time() - tp
            tot = lat + ((yh * leaf.grad).sum() if leaf.grad is not None else 0.0)
            (tot / args.grad_accum).backward()
        return np.array([l_sph.item(), l_mot.item(), l1s, lps, lat.item() + args.lam * pws, tdata, tpix])

    def save_state():
        """COLLECTIVE (all ranks call it): gathers every rank's RNG streams, rank 0 writes. Keeps the last two states:
        drop state_prev, write state.pt.tmp, state.pt -> state_prev.pt, tmp -> state.pt (disk peak = 2 states)."""
        mine = {"g": g.get_state(), "cuda": torch.cuda.get_rng_state(dev), "cpu": torch.get_rng_state()}
        allr = [None] * world
        if world > 1:
            dist.all_gather_object(allr, mine)
        else:
            allr = [mine]
        if not main_proc:
            return
        if osp.exists(sp_prev) and (osp.exists(sp) or not args.keep_prev_state):
            os.remove(sp_prev)
        tmp = sp + ".tmp"
        torch.save({"net": ff.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "step": step, "top": top, "resumes": resumes, "s_k": s_k, "base": base, "rng": allr,
                    "data_consumed_per_rank": step * args.grad_accum * args.batch_size, "args": vars(args)}, tmp)
        if osp.exists(sp) and args.keep_prev_state:
            os.replace(sp, sp_prev)
        os.replace(tmp, sp)  # atomic: a crash mid-write leaves the old state.pt intact

    def save_weights(path, extra):
        tmp = path + ".tmp"
        torch.save({"net": {k: v.half() if v.is_floating_point() and k != "s_k" else v for k, v in ema.state_dict().items()},
                    "args": vars(args), "step": step, "s_k": s_k, "xpred": FLOW} | extra, tmp)
        os.replace(tmp, path)

    log_path = osp.join(args.out, "log.jsonl")
    t0, s0, last_ck = time.time(), step, time.time()
    flag = torch.zeros(2, device=dev)
    ema_params, net_params = list(ema.parameters()), list(ff.parameters())
    acc, nacc, tlog = np.zeros(7), 0, time.time()
    torch.cuda.reset_peak_memory_stats(dev)
    while step < args.steps:
        opt.zero_grad(set_to_none=True)
        parts = sum(micro_step(a == args.grad_accum - 1) for a in range(args.grad_accum)) / args.grad_accum
        gn = torch.nn.utils.clip_grad_norm_(net.parameters(), args.clip)
        opt.step()
        sched.step()
        with torch.no_grad():
            torch._foreach_lerp_(ema_params, net_params, 1 - min(args.ema, (1 + step) / (10 + step)))
        step += 1
        acc += parts
        nacc += 1
        if step % args.log_every == 0 and main_proc:
            a = acc / nacc
            dt = (time.time() - tlog) / nacc
            rec = {"step": step, "loss": round(a[4], 5), "sphere": round(a[0], 5), "motion": round(a[1], 5), "l1": round(a[2], 5),
                   "lpips": round(a[3], 5), "gnorm": round(float(gn), 3), "lr": sched.get_last_lr()[0], "s_per_step": round(dt, 3),
                   "data_wait_s": round(a[5] * args.grad_accum, 3), "pix_s": round(a[6] * args.grad_accum, 3),
                   "peak_gib": round(torch.cuda.max_memory_allocated(dev) / 2**30, 2), "elapsed_s": round(time.time() - t0)}
            with open(log_path, "a") as fh:
                fh.write(json.dumps(rec) + "\n")
            log.info(f"step {step} loss {rec['loss']:.4f} (sph {rec['sphere']:.4f} mot {rec['motion']:.4f} L1 {rec['l1']:.4f} LPIPS {rec['lpips']:.4f}) "
                     f"gn {rec['gnorm']:.2f} lr {rec['lr']:.2e} | {dt:.2f} s/step (data {rec['data_wait_s']:.2f} pix {rec['pix_s']:.2f}) peak {rec['peak_gib']} GiB")
            acc, nacc, tlog = np.zeros(7), 0, time.time()
        elif step % args.log_every == 0:
            acc, nacc, tlog = np.zeros(7), 0, time.time()

        if step % args.eval_every == 0 or step == args.steps:
            te = time.time()
            v = evaluate(ema, val, bb, lp, dino, T, rank, world, dev, need_base=base is None)
            if base is None:
                base = {k: v.pop(k) for k in ("freeze_lpips", "truth_lpips", "freeze_fd_dino", "real_halves_fd_dino") if k in v}
                base["val_fp"] = val_fp
            v["lpips_rel"] = v["lpips"] / base["freeze_lpips"]
            v["motion_ok"] = v["pix_move_ratio"] >= args.motion_floor
            if main_proc:
                rec = {"step": step, "eval_s": round(time.time() - te)} | {f"val_{k}": x for k, x in v.items()} | {f"base_{k}": x for k, x in base.items()}
                with open(log_path, "a") as fh:
                    fh.write(json.dumps(rec) + "\n")
                log.info(f"VAL step {step}: LPIPS {v['lpips']:.4f} (freeze {base['freeze_lpips']:.4f}, truth {base['truth_lpips']:.4f}; rel {v['lpips_rel']:.4f}) "
                         f"motion {v['pix_move_ratio']:.3f}x real | flicker {v['pix_flicker']:.4f} (real {v['real_pix_flicker']:.4f}) | "
                         f"FD-DINO {v.get('fd_dino', float('nan')):.2f} (freeze {base.get('freeze_fd_dino', float('nan')):.2f}, real halves "
                         f"{base.get('real_halves_fd_dino', float('nan')):.2f}) | {v['windows']} windows, {rec['eval_s']} s")
                entry = {"key": list(sel_key(v, args.tie_tol)), "step": step, "lpips_rel": v["lpips_rel"], "lpips": v["lpips"],
                         "pix_move_ratio": v["pix_move_ratio"], "fd_dino": v.get("fd_dino"), "path": osp.join(args.out, "ckpt", "top", f"step_{step:08d}.pt")}
                if len(top) < args.keep_top or entry["key"] < top[-1]["key"]:
                    save_weights(entry["path"], {"val_metrics": v, "base": base})
                    top.append(entry)
                    top.sort(key=lambda r: r["key"])
                    for r in top[args.keep_top:]:
                        if osp.exists(r["path"]):
                            os.remove(r["path"])
                    top = top[:args.keep_top]
                    json.dump(top, open(osp.join(args.out, "ckpt", "top.json"), "w"), indent=1)
            tlog = time.time()
        if main_proc and step in args.keep_steps:
            save_weights(osp.join(args.out, "ckpt", f"keep_step_{step:08d}.pt"), {})
            log.info(f"kept fp16 EMA at step {step}")

        if step % args.sync_every == 0 or step == args.steps:
            if main_proc:
                if time.time() - last_ck > 60 * args.ckpt_minutes:
                    FLAGS["save"] = True
                if args.max_minutes and time.time() - t0 > 60 * args.max_minutes:
                    FLAGS["save"] = FLAGS["stop"] = True
                if stop_at and time.time() > stop_at - 60 * args.stop_margin_min:
                    log.info(f"allocation ends {time.strftime('%F %T', time.localtime(stop_at))}: save + exit")
                    FLAGS["save"] = FLAGS["stop"] = True
                for name, keys in (("SAVE", ("save",)), ("STOP", ("save", "stop"))):
                    f = osp.join(args.out, name)
                    if osp.exists(f):
                        os.remove(f)
                        for kk in keys:
                            FLAGS[kk] = True
            flag[0], flag[1] = float(FLAGS["save"]), float(FLAGS["stop"])
            if world > 1:
                dist.all_reduce(flag, op=dist.ReduceOp.MAX)
            if flag[0] > 0 or flag[1] > 0 or step == args.steps:
                save_state()
                log.info(f"state saved at step {step}")
                last_ck = time.time()
                FLAGS["save"] = False
                if flag[1] > 0:
                    break
    if main_proc and step >= args.steps:
        save_weights(osp.join(args.out, "ckpt", "final.pt"), {})
        open(osp.join(args.out, "DONE"), "w").write(json.dumps({"step": step, "top": top}))
        log.info(f"done: top {top}")
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()
    os._exit(0)  # persistent DataLoader workers on an infinite sampler: do not wait for them


if __name__ == "__main__":
    main()
