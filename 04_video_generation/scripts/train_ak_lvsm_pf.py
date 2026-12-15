"""LVSM-PF trainer on Animal Kingdom: FrameNet-PF recipe (losses, data, eval unchanged) on the R4 / LVSM body.

LVSM-PF (spherevideo/lvsm_pf.py): frame 0 enters as an image (+ fixed canonical camera rays), the frame index k as a
zero-init embedding on the target tokens, R4 latent head -> spherify. --init_r4 loads an R4 model_last.pt; --dec_init
loads an R4 decoder_last.pt into the SE2 decoder (default decoder job: sphere2-large-imagenet-fd-lite-256px, whose
encoder is bit-identical to the base one our AK cache was encoded with). Everything below is the FrameNet-PF trainer
docstring; "net(z0, k)" reads "net(z0, k, frame 0)" here.

FrameNet-PF trainer on Animal Kingdom (per-frame FrameNet, decoder trained jointly; 2026-11-30 recipe).

Model (spherevideo/framenet_pf.py): z^_k = exp_z0(s_k P_z0(net(z0, k))), one frame per row. A batch row group = one
training window; K frame indices per window (stratified: one per block of 32/K frames) run as B*K rows.

Loss per frame (pixel-led):
    L = w_pix (L1 + LPIPS)(D(z^_k), real frame k)                     D = SE2 decoder, TRAINED jointly (lr_dec)
      + w_lat [SmoothL1_0.1(z^_k, z_k) + mean_tokens (1 - cos(z^_k, z_k))]   (R4 token loss, latents on the sphere)
      + w_mot mean_j ||e_j - e_{j-1}||^2, e = s_k (P(y^) - y) / mean(s), e_0 = 0   (over the K sorted frames)
      + w_traj L_traj,  L_traj = mean_{i<j} (A^_ij - A_ij)^2 / mean_{i<j}(A_ij)^2   (per window; floor s_1 on the mean)
        A = (K+1)x(K+1) pairwise geodesic angles of {z0, z_k1..z_kK} (radians; pred A^ uses z^; row 0 = distance from
        the start, adjacent pairs = steps). w_traj default 0.6 = weighted pixel term at init (user decision 2026-11-30).
        (--shape_parts can add an extra profile MSE and a step-direction cosine; default 1,0,0 = off, logged only.)
        (y = log_z0(z_k) / s_k is the motion-term / eval reference)
The decoder and the net live in one module wrapped in DDP (one backward per micro-batch, decoder grads synced).
The encoder is never used at train time (targets = cached encoder latents).

Data: AK latent cache rank{r}/latents.f16 + rank{r}/index.json (per-video contiguous blocks). Train = RANDOM-START
windows: per train video, a start frame uniformly among the precomputed valid starts (>= --min_start, 33-frame window
without a frame-to-frame latent step above max(3 x video median step, 15 deg), steps from windowcuts_rank{r}.json).
Epoch = every train video once (in a seeded permutation). Val = the 151 val window-0s of manifest_final.csv as-is.
Test is never read. Real frames: JPEG cache via scripts/ak_frames.load_window (index within the block).

Validation (every --eval_every; EMA net + the CURRENT decoder; also the raw net): all 32 frames of every val window ->
decoded LPIPS vs real, freeze (decoded z0 x32) and decoded-truth baselines recomputed with the current decoder, pixel
motion ratio, flicker, FD-DINOv3, latent error (deg), latent motion ratio, ||y^||/||y||, distance-profile / pairwise
shape error. Selection: lowest val LPIPS among evals with pixel motion >= --motion_floor x real (below-floor evals rank
after). Checkpoints: ckpt/best.pt + ckpt/latest.pt (fp16 EMA net + fp16 decoder) only, and state.pt (full resumable
state incl. decoder + its AdamW state) every --ckpt_minutes, written atomically. Graceful save + exit before --stop_at.

--overfit N: train only on N fixed train windows (fixed starts) and validate on the same N windows.
--render N : at the end, rank 0 writes <out>/strip.mp4 (rows = N val windows, columns real | truth | pred) and
             <out>/strip_frames.png (frames 0, 8, 16, 24, 32 of each row) with the EMA net + current decoder.

  torchrun --standalone --nproc_per_node 4 04_video_generation/scripts/train_ak_lvsm_pf.py --out <run dir> --init_r4 <R4 model_last.pt> --dec_init <R4 decoder_last.pt>
"""
import argparse
import csv
import datetime
import json
import logging
import math
import os
import os.path as osp
import signal
import subprocess
import sys
import time
import zlib
from contextlib import nullcontext

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

sys.path.insert(0, osp.dirname(osp.dirname(osp.abspath(__file__))))
sys.path.insert(0, osp.dirname(osp.abspath(__file__)))
from halfsphere.geometry import exp_map, tangent  # noqa: E402
from spherevideo.baselines import geo_deg  # noqa: E402
from spherevideo.lvsm_pf import LVSMPF, load_r4  # noqa: E402
from spherevideo.predict import log_map  # noqa: E402

AK = "/fs/gamma-projects/audio/aryanvib/datasets/animal_kingdom"
p = argparse.ArgumentParser()
p.add_argument("--out", required=True)
# data
p.add_argument("--latent_dir", default=f"{AK}/se2_base256_fps8")
p.add_argument("--manifest", default="", help="'' = latent_dir/manifest_final.csv")
p.add_argument("--split_col", default="split")
p.add_argument("--frames_dir", default=f"{AK}/frames256_fps8")
p.add_argument("--videos_dir", default=f"{AK}/dataset")
p.add_argument("--workers", type=int, default=4)
p.add_argument("--T", type=int, default=32)
p.add_argument("--K", type=int, default=8, help="frames per window per step (stratified, one per block of T/K)")
p.add_argument("--min_start", type=int, default=4)
p.add_argument("--jump_mult", type=float, default=3.0)
p.add_argument("--jump_min_deg", type=float, default=15.0)
p.add_argument("--w_dir", type=float, default=0.0, help="direction loss: weighted (1 - cos) between predicted and real displacement from z0 (tangent at z0)")
p.add_argument("--overfit_list", default="", help="with --overfit: JSON list of fixed windows (video_id, shard, offset, f0) to train and validate on")
p.add_argument("--pix_last", type=int, default=0, help="1: pixel term on the last frame (k = T) of every window only")
p.add_argument("--overfit", type=int, default=0, help="N > 0: train AND validate on N fixed train windows")
p.add_argument("--sk_windows", type=int, default=2048)
# network
p.add_argument("--param", default="tangent", choices=["tangent", "direct"], help="tangent: exp_z0(s_k P(y^)); "
               "direct: spherify(head output tokens), no residual / s_k / exp map")
p.add_argument("--head_init", default="normal", choices=["normal", "zero"], help="output head weights N(0, 0.02) (R4) or zero")
p.add_argument("--width", type=int, default=768)
p.add_argument("--depth", type=int, default=12)
p.add_argument("--heads", type=int, default=12)
p.add_argument("--grad_ckpt", type=int, default=1, help="activation checkpointing on the net blocks")
p.add_argument("--dec_act_ckpt", type=int, default=1, help="activation checkpointing on the decoder blocks")
p.add_argument("--init_r4", default="", help="R4 model_last.pt (LVSMSphere state dict) to start the body + latent head from")
p.add_argument("--dec_init", default="", help="R4 decoder_last.pt (SE2 decoder state dict) loaded into the decoder before training")
p.add_argument("--shared_input", type=int, default=0, help="1: frame-0 tokens computed once per window and shared by its K frames (input tokens stop attending to targets; ~1.6-1.8x less body compute)")
p.add_argument("--fov_deg", type=float, default=60.0, help="field of view of the fixed canonical camera (Plucker rays)")
# speed options (defaults = original behaviour)
p.add_argument("--pix_frames", type=int, default=4, help="P frames per clip decoded for the pixel term (0 = all K; default 4 = user decision 2026-11-30, stratified 1 per K/P block); latent + "
               "trajectory terms always use all K")
p.add_argument("--dec_sdpa", default="keep", choices=["keep", "sdpa", "sdpa_fp32", "manual"], help="decoder attention kernel "
               "(keep = checkpoint's sdpa_fp32 = fp32 efficient/math; sdpa = bf16 flash / mem-efficient)")
p.add_argument("--lpips_cl", type=int, default=0, help="channels_last for LPIPS-VGG")
p.add_argument("--compile", type=int, default=0, help="1 = torch.compile the predictor; 2 = + every decoder block")
p.add_argument("--static_graph", type=int, default=0, help="DDP static_graph=True")
# loss
p.add_argument("--w_pix", type=float, default=1.0)
p.add_argument("--w_lat", type=float, default=0.1)
p.add_argument("--w_mot", type=float, default=0.001)
p.add_argument("--w_shape", "--w_traj", dest="w_shape", type=float, default=0.6, help="w_traj: weight of L_traj (pairwise geodesic-angle matrix MSE / mean real angle^2)")
p.add_argument("--shape_parts", default="1,0,0", help="relative weights of (pairwise L_traj, extra distance profile, step-direction cosine); user decision: L_traj only (1,0,0); the other two are logged only")
# optimisation
p.add_argument("--batch_size", type=int, default=4, help="windows per GPU per micro-step (x K frames)")
p.add_argument("--grad_accum", type=int, default=1)
p.add_argument("--lr", type=float, default=1e-4, help="body (R4 recipe)")
p.add_argument("--lr_head", type=float, default=1e-3)
p.add_argument("--lr_dec", type=float, default=1e-5)
p.add_argument("--min_lr_frac", type=float, default=0.0, help="OneCycle-style: cosine anneal to ~0 at --steps")
p.add_argument("--weight_decay", type=float, default=0.05)
p.add_argument("--warmup", type=int, default=-1, help="-1 = 5%% of --steps")
p.add_argument("--steps", type=int, default=30000)
p.add_argument("--ema", type=float, default=0.999)
p.add_argument("--clip", type=float, default=1.0)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--ddp_bf16", type=int, default=0, help="bf16-compress DDP gradients (multi-node)")
# validation / checkpoints
p.add_argument("--eval_every", type=int, default=1000)
p.add_argument("--eval_raw", type=int, default=1, help="also evaluate the raw (non-EMA) net (no FD)")
p.add_argument("--val_max", type=int, default=0)
p.add_argument("--val_bs", type=int, default=2)
p.add_argument("--motion_floor", type=float, default=0.5)
p.add_argument("--fd", type=int, default=1)
p.add_argument("--render", type=int, default=0, help="at the end: strip mp4 + PNG of the first N val windows")
p.add_argument("--sample_every_eval", type=int, default=0, help="1 = after every validation, rank 0 renders the 20 fixed sample "
               "windows (EMA net + current decoder) into --sample_out (strips + samples.json; failures are logged, non-fatal)")
p.add_argument("--sample_out", default=osp.join(osp.dirname(osp.dirname(osp.dirname(osp.abspath(__file__)))), "_setup/ucf/page/videos_ak/pf8"))
p.add_argument("--sample_showcase", default=osp.join(osp.dirname(osp.dirname(osp.dirname(osp.abspath(__file__)))), "_setup/ucf/paper/review/ak_showcase/showcase.json"))
p.add_argument("--sample_overfit_ref", default="/fs/gamma-projects/audio/aryanvib/ak_runs/pf_overfit/old_ref.json")
p.add_argument("--ckpt_minutes", type=float, default=10.0)
p.add_argument("--keep_every", type=int, default=0, help="also keep ckpt/step{N}.pt (fp16 EMA net + decoder) at evals on multiples of N steps and at the end")
p.add_argument("--decay_frac", type=float, default=1.0, help="LR: warmup, constant, then cosine to min_lr over the last decay_frac of the steps (1.0 = cosine over the whole run)")
p.add_argument("--sync_every", type=int, default=10)
p.add_argument("--log_every", type=int, default=10)
p.add_argument("--max_minutes", type=float, default=0)
p.add_argument("--stop_at", type=int, default=0)
p.add_argument("--stop_margin_min", type=float, default=10.0)
p.add_argument("--max_steps_run", type=int, default=0, help="stop (no save) after this many steps in this process (smoke tests)")
# SE2 decoder (base SE2, trained jointly)
p.add_argument("--dec_job", default="sphere2-large-imagenet-fd-lite-256px")
p.add_argument("--dec_ckpt", default="ep0299.pth")
p.add_argument("--dec_dev_dir", default="workspace")
args = p.parse_args()
if args.overfit_list and not args.overfit:
    p.error("--overfit_list needs --overfit N")
if args.warmup < 0:
    args.warmup = max(1, int(0.05 * args.steps))

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
log = logging.getLogger("pf")
FLAGS = {"save": False, "stop": False}


def on_signal(sig, frame):
    FLAGS["save"] = True
    FLAGS["stop"] = FLAGS["stop"] or sig == signal.SIGTERM


def slurm_end_time():
    jid = os.environ.get("SLURM_JOB_ID")
    if not jid:
        return 0
    try:
        e = subprocess.run(["squeue", "-j", jid, "-h", "-o", "%e"], capture_output=True, text=True, timeout=30).stdout.strip()
        return int(datetime.datetime.fromisoformat(e).timestamp())
    except Exception:
        return 0


def lr_at(s):
    if s < args.warmup:
        return (s + 1) / args.warmup
    d0 = max(args.warmup, args.steps - int(args.decay_frac * (args.steps - args.warmup)))  # decay start
    if s < d0:
        return 1.0
    u = min(1.0, (s - d0) / max(1, args.steps - d0))
    return args.min_lr_frac + (1 - args.min_lr_frac) * 0.5 * (1 + math.cos(math.pi * u))


# ============================================================================================================ data
def load_data():
    """train videos [{video_id, shard, start (abs row), n, valid: [f0, ...]}], val windows [{video_id, shard, offset, f0}]."""
    man = args.manifest or osp.join(args.latent_dir, "manifest_final.csv")
    rows = list(csv.DictReader(open(man)))
    shards = sorted({r["shard"] for r in rows})
    blocks, steps = {}, {}
    for s in shards:
        for v in json.load(open(osp.join(args.latent_dir, s, "index.json")))["videos"]:
            blocks[v["video_id"]] = (s, v["start"], v["n_frames"])
        for vid, d in json.load(open(osp.join(args.latent_dir, f"windowcuts_{s}.json"))).items():
            steps[vid] = (d["start"], np.asarray(d["steps"], dtype=np.float64))
    split = {}
    for r in rows:
        split.setdefault(r["video_id"], r[args.split_col].strip().lower())
    W = args.T + 1
    train, n_nostart, n_windows = [], 0, 0
    for vid in sorted(v for v, s in split.items() if s == "train"):
        sh, st, n = blocks[vid]
        st2, stp = steps[vid]
        assert st2 == st and len(stp) == n - 1, (vid, st, st2, len(stp), n)
        thr = max(args.jump_mult * float(np.median(stp)), args.jump_min_deg) if len(stp) else 0.0
        valid = [f for f in range(args.min_start, n - W + 1) if stp[f:f + W - 1].max() <= thr]
        if not valid:
            n_nostart += 1
            continue
        n_windows += len(valid)
        train.append({"video_id": vid, "shard": sh, "start": st, "n": n, "valid": valid})
    val = []
    for r in rows:
        if r[args.split_col].strip().lower() == "val" and int(r["chunk_idx"]) == 0:
            sh, st, n = blocks[r["video_id"]]
            val.append({"video_id": r["video_id"], "shard": sh, "offset": int(r["offset"]), "f0": int(r["offset"]) - st})
    val.sort(key=lambda r: r["video_id"])
    if args.val_max:
        val = val[::max(1, len(val) // args.val_max)][:args.val_max]
    assert not ({t["video_id"] for t in train} & {v["video_id"] for v in val})
    global TRAIN_ALL
    TRAIN_ALL = train  # s_k always from the full train set (also in --overfit mode)
    info = {"manifest": man, "train_videos": len(train), "train_videos_without_valid_start": n_nostart,
            "train_valid_starts": n_windows, "val_windows": len(val)}
    if args.overfit and args.overfit_list:
        train, val = [], []
        for w in json.load(open(args.overfit_list)):
            sh, st, n = blocks[w["video_id"]]
            assert sh == w["shard"] and w["offset"] - st == w["f0"] and 0 <= w["f0"] and w["f0"] + args.T < n, w
            train.append({"video_id": w["video_id"], "shard": sh, "start": st, "n": n, "valid": [w["f0"]]})
            val.append({"video_id": w["video_id"], "shard": sh, "offset": w["offset"], "f0": w["f0"]})
        info |= {"overfit_list": args.overfit_list, "overfit": [(t["video_id"], t["valid"][0]) for t in train]}
        return train, val, info
    if args.overfit:
        g = np.random.default_rng(1234)
        pick = sorted(g.choice(len(train), max(args.overfit, 10), replace=False).tolist())  # fixed pool: 1-clip set = 1st of 10
        train = [dict(train[i]) for i in pick]
        for t in train:
            t["valid"] = [t["valid"][int(g.integers(len(t["valid"])))]]  # one fixed start per video
        train = train[:args.overfit]
        val = [{"video_id": t["video_id"], "shard": t["shard"], "offset": t["start"] + t["valid"][0], "f0": t["valid"][0]} for t in train]
        info |= {"overfit": [(t["video_id"], t["valid"][0]) for t in train]}
    return train, val, info


class Lat:
    def __init__(self):
        self.mm = {}

    def rows(self, shard, idx):
        if shard not in self.mm:
            path = osp.join(args.latent_dir, shard, "latents.f16")
            n = osp.getsize(path) // (256 * 384 * 2)
            self.mm[shard] = np.memmap(path, dtype=np.float16, mode="r", shape=(n, 256, 384))
        return torch.from_numpy(np.ascontiguousarray(self.mm[shard][np.asarray(idx)]))


def load_frames(vid, f0, idx):
    from ak_frames import load_window
    return load_window(vid, f0, idx, root=args.frames_dir)


class TrainSet(torch.utils.data.Dataset):
    """item (video index, seed) -> z0 [N,D] f16, zk [K,N,D] f16, frames uint8 [K,3,H,W], ks [K] (1..T)."""

    def __init__(self, vids):
        self.vids, self.lat = vids, Lat()

    def __len__(self):
        return len(self.vids)

    def __getitem__(self, item):
        i, seed = item
        v = self.vids[i]
        g = np.random.default_rng(seed)
        f0 = v["valid"][int(g.integers(len(v["valid"])))]
        per = args.T // args.K
        ks = np.array([per * b + 1 + int(g.integers(per)) for b in range(args.K)])
        if args.pix_last:
            ks = np.append(ks, args.T)
        z = self.lat.rows(v["shard"], v["start"] + f0 + np.concatenate([[0], ks]))
        return z[0], z[1:], load_frames(v["video_id"], f0, np.concatenate([[0], ks])), torch.from_numpy(ks)  # frames 0, ks


class ValSet(torch.utils.data.Dataset):
    """item i -> z [T+1,N,D] f16, frames uint8 [T+1,3,H,W], i."""

    def __init__(self, rows):
        self.rows, self.lat = rows, Lat()

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        return self.lat.rows(r["shard"], np.arange(r["offset"], r["offset"] + args.T + 1)), load_frames(r["video_id"], r["f0"], range(args.T + 1)), i


class InfiniteSampler(torch.utils.data.Sampler):
    """(index, seed) stream; epoch e = permutation of all items (pure function of seed, e); rank takes perm[rank::world]."""

    def __init__(self, n, rank, world, seed, start=0):
        self.n, self.rank, self.world, self.seed, self.start = n, rank, world, seed, start

    def __iter__(self):
        e, skip = 0, self.start
        while True:
            g = torch.Generator().manual_seed(self.seed * 1000 + e)
            if args.overfit:  # tiny sets: draw clips WITH replacement (blocks of 1024 items per "epoch")
                perm = torch.randint(0, self.n, (1024 * self.world,), generator=g)
                seeds = torch.randint(0, 2**31 - 1, (1024 * self.world,), generator=g)
            else:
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


def loader(ds, sampler, bs, workers, persistent=False):
    return torch.utils.data.DataLoader(ds, batch_size=bs, sampler=sampler, num_workers=workers, pin_memory=True,
                                       persistent_workers=persistent and workers > 0, prefetch_factor=4 if workers else None,
                                       worker_init_fn=lambda _: torch.set_num_threads(1))


@torch.no_grad()
def horizon_scale(train, rank, world, dev):
    """s_k (rad) = mean angle(z0, z_k) over --sk_windows random-start train windows (deterministic, sharded over ranks)."""
    g = np.random.default_rng(12345)
    items = [(int(g.integers(len(train))), 0) for _ in range(args.sk_windows)]
    lat, T = Lat(), args.T
    acc = torch.zeros(2, T, device=dev, dtype=torch.float64)
    for vi, _ in items[rank::world]:
        v = train[vi]
        f0 = v["valid"][(vi * 7919) % len(v["valid"])]
        z = lat.rows(v["shard"], np.arange(v["start"] + f0, v["start"] + f0 + T + 1)).to(dev).float()
        acc[0] += torch.deg2rad(geo_deg(z[:1].expand(T, -1, -1), z[1:])).double()
        acc[1] += 1
    if world > 1:
        dist.all_reduce(acc)
    return (acc[0] / acc[1]).float().cpu()


# ============================================================================================================ geometry
def unit(z):  # [..., N, D] -> [..., L] unit vectors (fp32)
    z = z.flatten(-2).float()
    return z / z.norm(dim=-1, keepdim=True)


def pair_angles(u, ii, jj, eps=1e-10):
    """u [B,M,L] unit vectors -> angles (rad) [B,P] of the pairs (ii[p], jj[p]); chord form, finite gradient at 0."""
    d = u[:, ii] - u[:, jj]
    c = (d.square().sum(-1) + eps).sqrt()
    return 2 * torch.asin((c / 2).clamp(max=1 - 1e-7))


# ============================================================================================================ model + loss
def dir_cos(yh, y, z0):
    u = z0.flatten(-2).float()
    u = u / u.norm(dim=-1, keepdim=True)
    a = yh.flatten(-2).float()
    a = a - (a * u).sum(-1, keepdim=True) * u
    b = y.flatten(-2).float()
    nb = b.norm(dim=-1).clamp_min(1e-3)
    return (a * b).sum(-1) / ((a.square().sum(-1) + (0.01 * nb).square()).sqrt() * nb)


def dir_weight(v):
    n = v.flatten(-2).norm(dim=-1)
    return n / n.mean(-1, keepdim=True).clamp_min(1e-8)


class Joint(nn.Module):
    """net + decoder in one module (DDP syncs both). forward = training loss for one micro-batch."""

    def __init__(self, net, bb, lp):
        super().__init__()
        self.net, self.dec = net, bb.g.decoder
        self._ext = [bb, lp]  # not submodules (bb holds the decoder already; LPIPS is frozen)

    def forward(self, z0, zk, fr, ks):
        bb, lp = self._ext
        B, K = ks.shape
        N, D = z0.shape[1:]
        s_k = self.net.s_k
        z0r = z0[:, None].expand(B, K, N, D).reshape(B * K, N, D)
        zkr = zk.reshape(B * K, N, D)
        kr = ks.reshape(-1)
        img0 = fr[:, 0].float() / 255.0  # frame 0 in [0, 1] (LVSM input view)
        fr = fr[:, 1:]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if self.net.shared:
                yh = self.net.forward_group(img0, ks)
            else:
                i0r = img0[:, None].expand(B, K, *img0.shape[1:]).reshape(B * K, *img0.shape[1:])
                yh = self.net(z0r, kr, i0r)
        with torch.autocast("cuda", enabled=False):
            sk = s_k[kr - 1].view(-1, 1, 1)
            y = log_map(z0r, zkr) / sk
            zh = self.net.to_sphere(z0r, yh, kr)
            # unit-scale tangent of the prediction (motion term / step cosine): tangent param = P(y^); direct = log_z0(z^) / s_k
            yt = tangent(z0r, yh.float()) if self.net.param == "tangent" else log_map(z0r, zh) / sk
            # R4 token loss (dev-vinayak se3d/routes/r4_lvsm/train.py): SmoothL1(beta 0.1) + per-token (1 - cos), sphere latents
            l_lat = F.smooth_l1_loss(zh, zkr, beta=0.1) + (1 - F.cosine_similarity(zh, zkr, dim=-1).mean())
            e = ((yt - y) * sk / s_k.mean()).view(B, K, N, D)
            l_mot = torch.cat([e[:, :1], e[:, 1:] - e[:, :-1]], 1).square().mean()
            M = K + 1
            ii, jj = torch.triu_indices(M, M, 1, device=z0.device)
            up = unit(torch.cat([z0[:, None], zh.view(B, K, N, D)], 1))
            ur = unit(torch.cat([z0[:, None], zk], 1))
            A_h, A_r = pair_angles(up, ii, jj), pair_angles(ur, ii, jj).detach()
            m2 = A_r.mean(1, keepdim=True).clamp_min(float(s_k[0])).square()  # floor = mean 1-frame angle (static windows)
            prof = ii == 0  # pairs (0, j) = distance from the start
            l_pair = ((A_h - A_r).square() / m2).mean()
            l_prof = ((A_h[:, prof] - A_r[:, prof]).square() / m2).mean()
            # step-direction cosine: consecutive steps over (z0, z_k1..z_kK) in the tangent at z0 (unscaled), pred vs real
            th, tr = (yt * sk).view(B, K, N * D), (y * sk).view(B, K, N * D)
            dh = torch.cat([th[:, :1], th[:, 1:] - th[:, :-1]], 1)
            dr = torch.cat([tr[:, :1], tr[:, 1:] - tr[:, :-1]], 1)
            nr = dr.norm(dim=-1)
            ok = (nr > 1e-3).float()  # duplicated real frames: zero real step, direction undefined -> skipped
            nrs = nr.clamp_min(1e-3)
            cos = (dh * dr).sum(-1) / ((dh.square().sum(-1) + (0.01 * nrs).square()).sqrt() * nrs)
            l_cos = ((1 - cos) * ok).sum() / ok.sum().clamp_min(1)
            l_shape = SP[0] * l_pair + SP[1] * l_prof + SP[2] * l_cos
            cd = dir_cos(yt, y, z0r).view(B, K)
            l_dir = (dir_weight((y * sk).view(B, K, N, D)) * (1 - cd)).mean()
        P = args.pix_frames or K
        if args.pix_last:
            rows = torch.arange(B, device=z0.device) * K + (K - 1)
            zpix, tgt = zh[rows], fr.reshape(B * K, *fr.shape[2:])[rows].float() / 127.5 - 1
        elif P < K:  # pixel term on P of the K frames per clip: one random frame per block of K/P sorted frames
            g = K // P
            idx = torch.arange(P, device=z0.device) * g + torch.randint(0, g, (B, P), device=z0.device)  # [B,P]
            rows = (torch.arange(B, device=z0.device)[:, None] * K + idx).reshape(-1)
            zpix, tgt = zh[rows], fr.reshape(B * K, *fr.shape[2:])[rows].float() / 127.5 - 1
        else:
            zpix, tgt = zh, fr.reshape(B * K, *fr.shape[2:]).float() / 127.5 - 1
        x = bb.decode(zpix, 0.0).float().clamp(-1, 1)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if args.lpips_cl:
                lpv = lp.fn(x.contiguous(memory_format=torch.channels_last), tgt.contiguous(memory_format=torch.channels_last)).view(-1).float()
            else:
                lpv = lp.fn(x, tgt).view(-1).float()
        l1 = (x - tgt).abs().mean()
        lpm = lpv.mean()
        tot = args.w_pix * (l1 + lpm) + args.w_lat * l_lat + args.w_mot * l_mot + args.w_shape * l_shape + args.w_dir * l_dir
        with torch.no_grad():
            ang = torch.rad2deg(A_h[:, prof]).mean() / torch.rad2deg(A_r[:, prof]).mean().clamp_min(1e-6)
        return tot, torch.stack([tot.detach(), l1.detach(), lpm.detach(), l_lat.detach(), l_mot.detach(), l_shape.detach(),
                                 l_pair.detach(), l_prof.detach(), l_cos.detach(), ang, l_dir.detach(), cd.mean().detach()])


PARTS = ["loss", "l1", "lpips", "lat", "mot", "shape", "pair", "prof", "cos", "move_ratio", "dir", "dir_cos"]
SP = [float(x) for x in args.shape_parts.split(",")]


def ckpt_decoder_blocks(dec):
    """activation checkpointing on every decoder block (forward patched on the instance; state_dict unchanged)."""
    for blk in dec.blocks:
        f = blk.forward

        def fwd(x, cond=None, rope=None, mod=None, _f=f):
            if torch.is_grad_enabled():
                return checkpoint(_f, x, cond, rope, mod, use_reentrant=False)
            return _f(x, cond, rope, mod)
        blk.forward = fwd


# ============================================================================================================ eval
def frechet(a, b):
    from scipy import linalg
    mu1, mu2 = a.mean(0), b.mean(0)
    s1, s2 = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    cs = linalg.sqrtm(s1 @ s2)
    cs = cs[0] if isinstance(cs, tuple) else cs
    return float(((mu1 - mu2) ** 2).sum() + np.trace(s1 + s2 - 2 * cs.real))


class DinoFeats:  # DINOv3 CLS of decoded frames, as train_ak.py / eval_frameflow --feat_fd
    def __init__(self, dev):
        from transformers import AutoModel
        self.m = AutoModel.from_pretrained("facebook/dinov3-vits16plus-pretrain-lvd1689m", local_files_only=True).to(dev).eval().requires_grad_(False)
        self.mu = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
        self.sd = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)

    @torch.no_grad()
    def __call__(self, x):
        x = F.interpolate((x + 1) / 2, size=224, mode="bicubic", align_corners=False).clamp(0, 1)
        x = (x - self.mu) / self.sd
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return self.m(pixel_values=x).last_hidden_state[:, 0].float().cpu()


@torch.no_grad()
def evaluate(net, val, bb, lp, dino, rank, world, dev, base=True, keep=None):
    """All T frames of every val window. base: also freeze + decoded-truth (current decoder) and FD of freeze.
    keep: dict -> filled with decoded frames of the first windows (rank 0 only; for renders)."""
    T = args.T
    was = net.training
    net.eval()
    dec = lambda z: torch.cat([bb.decode(z[i:i + 33], 0.0) for i in range(0, z.shape[0], 33)]).float().clamp(-1, 1)
    keys = ["lpips", "flick", "move", "real_move", "real_flick", "n", "freeze_lpips", "truth_lpips", "lat_err", "lat_move",
            "real_lat_move", "ynorm", "rynorm", "prof_err", "shape_mse", "shape_ref", "step_cos", "dir_cos", "dir_deg", "truth_move"]
    acc = dict.fromkeys(keys, 0.0)
    acc_k = torch.zeros(3, T, device=dev, dtype=torch.float64)
    fe = {"gen": [], "real": [], "freeze": []}
    idx = list(range(rank, len(val), world))
    dl = loader(ValSet(val), idx, args.val_bs, min(args.workers, 2))
    pix_move = lambda x: (x[1:T + 1] - x[:1]).abs().mean(dim=(1, 2, 3)) / 2
    M = T + 1
    ii, jj = torch.triu_indices(M, M, 1, device=dev)
    for z, fr, wi in dl:
        z = z.to(dev).float()
        real = fr.to(dev).float() / 127.5 - 1
        B = z.shape[0]
        z0 = z[:, 0]
        zr = z0[:, None].expand(B, T, *z0.shape[1:]).reshape(B * T, *z0.shape[1:])
        kr = torch.arange(1, T + 1, device=dev).repeat(B)
        img0 = (real[:, 0] + 1) / 2
        i0r = img0[:, None].expand(B, T, *img0.shape[1:]).reshape(B * T, *img0.shape[1:])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if net.shared:
                yh = torch.cat([net.forward_group(img0[b:b + 1], kr[b * T:(b + 1) * T].view(1, T)) for b in range(B)])
            else:
                yh = torch.cat([net(zr[i:i + 16], kr[i:i + 16], i0r[i:i + 16]) for i in range(0, B * T, 16)])
        zh = net.to_sphere(zr, yh, kr).view(B, T, *z0.shape[1:])
        y = log_map(zr, z[:, 1:].reshape(B * T, *z0.shape[1:])) / net.s_k[kr - 1].view(-1, 1, 1)
        sk = net.s_k[kr - 1].view(-1, 1, 1)
        yp = tangent(zr, yh.float()) if net.param == "tangent" else log_map(zr, zh.reshape(B * T, *z0.shape[1:])) / sk
        acc["ynorm"] += float(yp.flatten(1).norm(dim=1).sum())  # ||y^|| / ||y|| on the tangent at z0 (unit scale)
        acc["rynorm"] += float(y.flatten(1).norm(dim=1).sum())
        th, tr = (yp * sk).view(B, T, -1), (y * sk).view(B, T, -1)
        dh, dr = torch.cat([th[:, :1], th[:, 1:] - th[:, :-1]], 1), torch.cat([tr[:, :1], tr[:, 1:] - tr[:, :-1]], 1)
        acc["step_cos"] += float(F.cosine_similarity(dh, dr, dim=-1).mean(1).sum())
        dcv = F.cosine_similarity(th, tr, dim=-1)
        dok = (tr.norm(dim=-1) > 1e-3).float()
        dden = dok.sum(1).clamp_min(1)
        acc["dir_cos"] += float(((dcv * dok).sum(1) / dden).sum())
        acc["dir_deg"] += float(((torch.rad2deg(torch.acos(dcv.clamp(-1, 1))) * dok).sum(1) / dden).sum())
        for b in range(B):
            gd = geo_deg(zh[b], z[b, 1:])
            acc["lat_err"] += float(gd.mean())
            acc["lat_move"] += float(geo_deg(z0[b:b + 1].expand(T, -1, -1), zh[b]).mean())
            acc["real_lat_move"] += float(geo_deg(z0[b:b + 1].expand(T, -1, -1), z[b, 1:]).mean())
            Ah = pair_angles(unit(torch.cat([z0[b:b + 1], zh[b]]))[None], ii, jj)[0]
            Ar = pair_angles(unit(z[b])[None], ii, jj)[0]
            pr = ii == 0
            acc["prof_err"] += float(torch.rad2deg((Ah[pr] - Ar[pr]).abs()).mean())
            acc["shape_mse"] += float(((Ah - Ar).square()).mean())
            acc["shape_ref"] += float(Ar.mean().square())
            x = dec(torch.cat([z0[b:b + 1], zh[b]]))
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
            xt = None
            if base:
                x0 = x[:1].expand(T, -1, -1, -1)
                acc["freeze_lpips"] += float(lp.full(x0, real[b, 1:]).mean())
                xt = dec(z[b, 1:])
                acc["truth_lpips"] += float(lp.full(xt, real[b, 1:]).mean())
                acc["truth_move"] += float(pix_move(torch.cat([x[:1], xt])).sum())
                if dino is not None:
                    fe["freeze"].append(dino(x[:1]).expand(T, -1))
            if keep is not None and len(keep.get("pred", [])) < args.render and rank == 0:
                keep.setdefault("pred", []).append(x.cpu())
                keep.setdefault("real", []).append(real[b].cpu())
                keep.setdefault("truth", []).append(torch.cat([x[:1], xt if xt is not None else dec(z[b, 1:])]).cpu())
    t = torch.tensor([acc[k] for k in keys], device=dev, dtype=torch.float64)
    if world > 1:
        dist.all_reduce(t)
        dist.all_reduce(acc_k)
    acc = dict(zip(keys, t.tolist()))
    n = max(acc["n"], 1)
    r = {"lpips": acc["lpips"] / n, "pix_flicker": acc["flick"] / n, "real_pix_flicker": acc["real_flick"] / n,
         "pix_move_ratio": float(acc_k[1].sum() / acc_k[2].sum().clamp_min(1e-12)),
         "lat_err_deg": acc["lat_err"] / n, "lat_move_ratio": acc["lat_move"] / max(acc["real_lat_move"], 1e-12),
         "ynorm_ratio": acc["ynorm"] / max(acc["rynorm"], 1e-12), "prof_err_deg": acc["prof_err"] / n,
         "shape_mse_rel": acc["shape_mse"] / max(acc["shape_ref"], 1e-12),"step_cos": acc["step_cos"] / n, "dir_cos": acc["dir_cos"] / n, "dir_deg": acc["dir_deg"] / n,
         "lpips_k": [round(float(v) / n, 4) for v in acc_k[0]], "windows": int(acc["n"])}
    if base:
        r["freeze_lpips"], r["truth_lpips"] = acc["freeze_lpips"] / n, acc["truth_lpips"] / n
        r["truth_pix_move_ratio"] = float(acc["truth_move"] / acc_k[2].sum().clamp_min(1e-12))
    if dino is not None:
        cat = lambda L: torch.cat(L).numpy() if L else np.zeros((0, 384), np.float32)
        loc = {k: cat(v) for k, v in fe.items()}
        if world > 1:
            allf = [None] * world
            dist.all_gather_object(allf, loc)
            loc = {k: np.concatenate([a[k] for a in allf]) for k in loc}
        if len(loc["real"]) > 400:
            r["fd_dino"] = frechet(loc["gen"], loc["real"])
            if base:
                r["freeze_fd_dino"] = frechet(loc["freeze"], loc["real"])
    net.train(was)
    return r


def render(keep, out):
    """strip mp4 (rows = windows, columns real | truth | pred) + PNG of frames 0, 8, 16, 24, 32."""
    rows = []
    for rl, tr, pr in zip(keep["real"], keep["truth"], keep["pred"]):
        rows.append(torch.cat([rl, tr, pr], dim=3))  # [33,3,H,3W]
    v = torch.cat(rows, dim=2)  # [33,3,nH,3W]
    v = ((v.clamp(-1, 1) + 1) * 127.5).round().byte().permute(0, 2, 3, 1).contiguous().numpy()
    H, W = v.shape[1:3]
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", "8", "-i", "-",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-movflags", "+faststart", osp.join(out, "strip.mp4")],
                   input=v.tobytes(), check=True)
    from PIL import Image
    sel = [0, 8, 16, 24, 32]
    Image.fromarray(np.concatenate([v[i] for i in sel], axis=1)).save(osp.join(out, "strip_frames.png"))


# ============================================================================================================ per-eval samples
SAMPLES = {}  # lazily filled on rank 0: strip name -> {"windows", "z" [5,33,N,D] f16 CPU, "real" uint8 [5,33,3,H,W]}


def sample_windows():
    """20 fixed windows in 4 strips of 5: trainA = the 5 train showcase windows, trainB / trainC = the 10 windows of the
    10-clip overfit test (pf_overfit/old_ref.json 'windows' = [video_id, start frame in the video]), test = the 5 test
    showcase windows (display only: never used for training or selection)."""
    sc = json.load(open(args.sample_showcase))
    blocks = {}
    for sh in sorted({w["shard"] for w in sc} | {f"rank{r}" for r in range(8)}):
        ip = osp.join(args.latent_dir, sh, "index.json")
        if osp.exists(ip):
            for v in json.load(open(ip))["videos"]:
                blocks[v["video_id"]] = (sh, v["start"], v["n_frames"])
    W = lambda vid, f0, wid, desc: {"id": wid, "video_id": vid, "shard": blocks[vid][0], "offset": blocks[vid][1] + int(f0),
                                    "f0": int(f0), "desc": desc}
    show = {s: [W(w["video_id"], w["first_frame"], w["id"], w["desc"]) for w in sc if w["split"] == s] for s in ("train", "test")}
    for s in ("train", "test"):
        for w, raw in zip(show[s], [w for w in sc if w["split"] == s]):
            assert w["offset"] == int(raw["offset"]), (w, raw["offset"])
    ov = [W(vid, f0, f"ov{j:02d}", f"overfit-10 window {j}: {vid} @ frame {f0}")
          for j, (vid, f0) in enumerate(json.load(open(args.sample_overfit_ref))["windows"])]
    strips = {"trainA": show["train"], "trainB": ov[:5], "trainC": ov[5:10], "test": show["test"]}
    assert all(len(v) == 5 for v in strips.values()), {k: len(v) for k, v in strips.items()}
    lat = Lat()
    for name, ws in strips.items():
        for w in ws:
            assert w["f0"] >= 0 and w["f0"] + args.T < blocks[w["video_id"]][2], w
        SAMPLES[name] = {"windows": ws,
                         "z": torch.stack([lat.rows(w["shard"], np.arange(w["offset"], w["offset"] + args.T + 1)) for w in ws]),
                         "real": torch.stack([load_frames(w["video_id"], w["f0"], range(args.T + 1)) for w in ws])}


def write_strip(rows, path):
    """rows: list of 5 uint8 [33,3,256,256] -> 1280x256 mp4, 8 fps, h264 yuv420p crf 18, faststart (= ak_ckpt_render.write_strip)."""
    strip = torch.cat(list(rows), dim=3).permute(0, 2, 3, 1).contiguous().numpy()
    tmp = f"{path}.{os.getpid()}.tmp.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{strip.shape[2]}x{strip.shape[1]}",
                    "-framerate", "8", "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", "18", "-pix_fmt", "yuv420p",
                    "-movflags", "+faststart", "-r", "8", tmp], input=strip.tobytes(), check=True)
    os.replace(tmp, path)


@torch.no_grad()
def sample_strips(net, bb, lp, step, dev):
    """rank 0, after a validation: EMA net (all k = 1..32 of a window in one batch) + the CURRENT decoder on the 20 fixed
    windows -> <sample_out>/step<NNNNN>_<strip>.mp4 (real frame 0, then 32 decoded predictions), truth_step<NNNNN>_<strip>.mp4
    (decoded encoder latents, current decoder), real_<strip>.mp4 (once), rows appended to samples.json. Never raises."""
    t0 = time.time()
    try:
        out = args.sample_out
        os.makedirs(out, exist_ok=True)
        if not SAMPLES:
            sample_windows()
            wj = osp.join(out, "windows.json")
            json.dump({k: v["windows"] for k, v in SAMPLES.items()}, open(wj + ".tmp", "w"), indent=1)
            os.replace(wj + ".tmp", wj)
        T = args.T
        was = net.training
        net.eval()
        dec = lambda z: torch.cat([bb.decode(z[i:i + 33], 0.0) for i in range(0, z.shape[0], 33)]).float().clamp(-1, 1)
        u8 = lambda x: ((x + 1) * 127.5).round().clamp(0, 255).to(torch.uint8).cpu()
        pix_move = lambda x: (x[1:T + 1] - x[:1]).abs().mean(dim=(1, 2, 3)) / 2
        rows_out = []
        for name, S in SAMPLES.items():
            z = S["z"].to(dev).float()
            real_u8 = S["real"]
            real = real_u8.to(dev).float() / 127.5 - 1
            rp, rt, lps, tls, errs = [], [], [], [], []
            mv = tmv = rmv = 0.0
            for b in range(z.shape[0]):
                zh = net.sample(z[b:b + 1, 0], (real[b:b + 1, 0] + 1) / 2, T, chunk=16)[0].float()
                x = dec(torch.cat([z[b, :1], zh]))
                xt = dec(z[b])
                lps.append(float(lp.full(x[1:], real[b, 1:]).mean()))
                tls.append(float(lp.full(xt[1:], real[b, 1:]).mean()))
                errs.append(float(geo_deg(zh, z[b, 1:]).mean()))
                mv += float(pix_move(x).sum())
                tmv += float(pix_move(xt).sum())
                rmv += float(pix_move(real[b]).sum())
                rp.append(torch.cat([real_u8[b, :1], u8(x[1:])]))
                rt.append(torch.cat([real_u8[b, :1], u8(xt[1:])]))
            fn, tfn = f"step{step:05d}_{name}.mp4", f"truth_step{step:05d}_{name}.mp4"
            write_strip(rp, osp.join(out, fn))
            write_strip(rt, osp.join(out, tfn))
            if not osp.exists(osp.join(out, f"real_{name}.mp4")):
                write_strip([real_u8[b] for b in range(real_u8.shape[0])], osp.join(out, f"real_{name}.mp4"))
            rows_out.append({"step": step, "split": name, "file": fn, "lpips": round(float(np.mean(lps)), 5),
                             "motion_ratio": round(mv / max(rmv, 1e-12), 4), "lat_err": round(float(np.mean(errs)), 4),
                             "lpips_per_window": [round(v, 4) for v in lps], "truth_file": tfn,
                             "truth_lpips": round(float(np.mean(tls)), 5), "truth_motion_ratio": round(tmv / max(rmv, 1e-12), 4),
                             "real_file": f"real_{name}.mp4", "run": args.out})
        net.train(was)
        sj = osp.join(out, "samples.json")
        prev = json.load(open(sj)) if osp.exists(sj) else []
        prev = [r for r in prev if not (r["step"] == step and r.get("run") == args.out)] + rows_out
        json.dump(prev, open(sj + ".tmp", "w"), indent=1)
        os.replace(sj + ".tmp", sj)
        log.info(f"samples step {step}: " + ", ".join(f"{r['split']} lpips {r['lpips']:.4f} motion {r['motion_ratio']:.2f}" for r in rows_out)
                 + f" | {time.time() - t0:.0f} s -> {out}")
    except Exception as ex:  # noqa: BLE001  (never stop training for a render)
        import traceback
        log.warning(f"sample_strips failed at step {step} ({ex!r}); training continues\n{traceback.format_exc()}")


# ============================================================================================================ main
def main():
    world = int(os.environ.get("WORLD_SIZE", 1))
    rank = int(os.environ.get("RANK", 0))
    local = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local)
    dev = torch.device("cuda", local)
    if world > 1:
        dist.init_process_group("nccl", device_id=dev, timeout=datetime.timedelta(minutes=20))
    main_proc = rank == 0
    if not main_proc:
        log.setLevel(logging.WARNING)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGUSR1, on_signal)
    os.makedirs(osp.join(args.out, "ckpt"), exist_ok=True)
    T = args.T
    assert T % args.K == 0

    train, val, dinfo = load_data()
    log.info(f"data {json.dumps(dinfo)}")
    sp = osp.join(args.out, "state.pt")
    state = None
    if osp.exists(sp):
        state = torch.load(sp, map_location="cpu", weights_only=False)
        log.info(f"loading {sp} (step {state['step']})")
    stop_at = args.stop_at or slurm_end_time()
    if stop_at:
        log.info(f"graceful stop at {time.strftime('%F %T', time.localtime(stop_at - 60 * args.stop_margin_min))}")
    if state is not None:
        s_k = state["s_k"]
    else:
        t0 = time.time()
        s_k = horizon_scale(TRAIN_ALL, rank, world, dev)
        log.info(f"s_k from {args.sk_windows} random-start train windows in {time.time() - t0:.0f} s")
    log.info(f"s_k(deg) {[round(math.degrees(v), 2) for v in s_k[::4].tolist()]} .. {math.degrees(s_k[-1]):.2f}")

    from halfsphere.backbone import SE2Backbone
    from halfsphere.metrics import HalfLPIPS
    bb = SE2Backbone.from_checkpoint(args.dec_job, ckpt_fname=args.dec_ckpt, dev_dir=args.dec_dev_dir, device=dev,
                                     compute_dtype=torch.bfloat16)
    bb.g.encoder = None  # frozen + unused at train time
    if args.dec_init and state is None:
        dsd = torch.load(args.dec_init, map_location="cpu", weights_only=True)
        ref = bb.g.decoder.state_dict()
        bb.g.decoder.load_state_dict({k: v.to(ref[k].dtype) for k, v in dsd.items()}, strict=True)
        log.info(f"decoder initialised from {args.dec_init} ({len(dsd)} tensors)")
        del dsd, ref
    build = lambda: LVSMPF(s_k, fov_deg=args.fov_deg, grad_ckpt=bool(args.grad_ckpt), shared=bool(args.shared_input))
    net = build()
    if args.init_r4 and state is None:
        load_r4(net, args.init_r4)
        log.info(f"LVSM body + latent head initialised from {args.init_r4} (k_embed zero-init)")
    net = net.to(dev)
    ema = build().to(dev).requires_grad_(False)
    ema.load_state_dict(net.state_dict())
    bb.g.requires_grad_(False)
    decm = bb.g.decoder
    decm.requires_grad_(True)
    decm.eval()
    if args.dec_act_ckpt:
        ckpt_decoder_blocks(decm)
    lp = HalfLPIPS(dev)
    lp.fn.requires_grad_(False)
    dino = DinoFeats(dev) if args.fd else None

    # decoder params that never receive a gradient through decode() (e.g. unused embeddings) are frozen (DDP-safe)
    probe = decm(torch.randn(1, 256, 384, device=dev), torch.full((1,), bb.num_classes, device=dev, dtype=torch.long),
                 alpha=torch.zeros(1, 1, 1, device=dev))
    probe.float().square().mean().backward()
    unused = [n for n, q in decm.named_parameters() if q.grad is None]
    for n, q in decm.named_parameters():
        if q.grad is None:
            q.requires_grad_(False)
        q.grad = None
    del probe
    dec_params = [q for q in decm.parameters() if q.requires_grad]
    if state is not None:
        net.load_state_dict(state["net"]); ema.load_state_dict(state["ema"]); decm.load_state_dict(state["dec"])
    if args.dec_sdpa != "keep":
        for m in decm.modules():
            if hasattr(m, "sdpa_mode"):
                m.sdpa_mode = args.dec_sdpa
    if args.lpips_cl:
        lp.fn.to(memory_format=torch.channels_last)
    if args.compile:
        net.compile()  # in place: parameters / state_dict keys unchanged
        if args.shared_input:  # forward_group is not forward: compile the shared block function it calls
            import spherevideo.lvsm_pf as lvsm_mod
            lvsm_mod._shared_block = torch.compile(lvsm_mod._shared_block)
        if args.compile >= 2:
            for blk in decm.blocks:
                blk.compile()

    # head LR group (lr_head): R4's latent head + the new frame embedding (as R4's --lr_head for its new head)
    head_w = [net.latent_head[1].weight]
    head_nd = [net.latent_head[0].weight, net.latent_head[1].bias, net.k_embed.weight]
    hid = {id(q) for q in head_w + head_nd}
    decay, no_decay = [], []
    for n_, q in net.named_parameters():
        if id(q) in hid:
            continue
        (decay if q.ndim >= 2 else no_decay).append(q)
    opt = torch.optim.AdamW([{"params": decay, "lr": args.lr, "weight_decay": args.weight_decay},
                             {"params": no_decay, "lr": args.lr, "weight_decay": 0.0},
                             {"params": head_w, "lr": args.lr_head, "weight_decay": args.weight_decay},
                             {"params": head_nd, "lr": args.lr_head, "weight_decay": 0.0},
                             {"params": dec_params, "lr": args.lr_dec, "weight_decay": 0.0}], betas=(0.9, 0.95), fused=True)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    step, best, resumes, rng = 0, None, 0, None
    if state is not None:
        opt.load_state_dict(state["opt"]); sched.load_state_dict(state["sched"])
        step, best, resumes = state["step"], state.get("best"), state.get("resumes", 0) + 1
        rng = state.get("rng")
        if rng is not None and len(rng) != world:
            log.warning(f"state saved with world {len(rng)}, now {world}: RNG re-seeded, data position approximate")
            rng = None
        consumed = state["consumed_total"] // world
    else:
        consumed = 0
    del state
    nparam = sum(q.numel() for q in net.parameters())
    ndec = sum(q.numel() for q in dec_params)
    if main_proc:
        json.dump(vars(args) | {"world": world, "s_k": s_k.tolist(), "params": nparam, "dec_params_trained": ndec,
                                "dec_params_frozen_unused": unused, "data": dinfo}, open(osp.join(args.out, "args.json"), "w"), indent=1)
        log.info(f"LVSM-PF (24 x 768, init_r4={bool(args.init_r4)}, dec_init={bool(args.dec_init)}, dec={args.dec_job}): {nparam / 1e6:.1f}M params; decoder {ndec / 1e6:.1f}M trained "
                 f"({len(unused)} unused frozen); global batch {args.batch_size * world * args.grad_accum} windows x K={args.K}; "
                 f"step {step}/{args.steps} (resume #{resumes})")

    joint = Joint(net, bb, lp)
    model = joint
    if world > 1:
        model = nn.parallel.DistributedDataParallel(joint, device_ids=[local], broadcast_buffers=False, gradient_as_bucket_view=True,
                                                    static_graph=bool(args.static_graph))
        if args.ddp_bf16:
            from torch.distributed.algorithms.ddp_comm_hooks import default_hooks
            model.register_comm_hook(None, default_hooks.bf16_compress_hook)
    data = iter(loader(TrainSet(train), InfiniteSampler(len(train), rank, world, args.seed, consumed),
                       args.batch_size, args.workers, persistent=True))
    if rng is not None:
        torch.cuda.set_rng_state(rng[rank]["cuda"].cpu(), dev)
        torch.set_rng_state(rng[rank]["cpu"].cpu())

    def micro_step(sync):
        tw = time.time()
        z0, zk, fr, ks = next(data)
        tdata = time.time() - tw
        z0 = z0.to(dev, non_blocking=True).float()
        zk = zk.to(dev, non_blocking=True).float()
        fr = fr.to(dev, non_blocking=True)
        ks = ks.to(dev, non_blocking=True)
        with (model.no_sync() if world > 1 and not sync else nullcontext()):
            tot, parts = model(z0, zk, fr, ks)
            (tot / args.grad_accum).backward()
        return parts.float().cpu().numpy(), tdata

    def save_state():
        mine = {"cuda": torch.cuda.get_rng_state(dev), "cpu": torch.get_rng_state()}
        allr = [None] * world
        if world > 1:
            dist.all_gather_object(allr, mine)
        else:
            allr = [mine]
        if not main_proc:
            return
        tmp = sp + ".tmp"
        torch.save({"net": net.state_dict(), "ema": ema.state_dict(), "dec": decm.state_dict(), "opt": opt.state_dict(),
                    "sched": sched.state_dict(), "step": step, "best": best, "resumes": resumes, "s_k": s_k, "rng": allr,
                    "consumed_total": step * args.grad_accum * args.batch_size * world, "args": vars(args)}, tmp)
        os.replace(tmp, sp)

    def save_weights(path, extra):
        tmp = path + ".tmp"
        h = lambda sd: {k: v.half() if v.is_floating_point() and k != "s_k" else v for k, v in sd.items()}
        torch.save({"net": h(ema.state_dict()), "dec": h(decm.state_dict()), "args": vars(args), "step": step, "s_k": s_k,
                    "model": "lvsm_pf"} | extra, tmp)
        os.replace(tmp, path)

    log_path = osp.join(args.out, "log.jsonl")
    t0, last_ck, s_start = time.time(), time.time(), step
    flag = torch.zeros(2, device=dev)
    ema_params, net_params = list(ema.parameters()), list(net.parameters())
    acc, nacc, tlog, twait = np.zeros(len(PARTS)), 0, time.time(), 0.0
    n_skip = 0
    torch.cuda.reset_peak_memory_stats(dev)
    net.train()
    while step < args.steps:
        opt.zero_grad(set_to_none=True)
        parts = np.zeros(len(PARTS))
        for a in range(args.grad_accum):
            pa, tw = micro_step(a == args.grad_accum - 1)
            parts += pa / args.grad_accum
            twait += tw
        gn = torch.nn.utils.clip_grad_norm_(net.parameters(), args.clip)
        gd = torch.nn.utils.clip_grad_norm_(dec_params, args.clip)
        if not (torch.isfinite(gn) and torch.isfinite(gd)):  # grads are all-reduced: every rank skips together
            n_skip += 1
            log.warning(f"non-finite grad norm at step {step} (net {float(gn)}, dec {float(gd)}): step skipped ({n_skip} so far)")
            opt.zero_grad(set_to_none=True)
            parts = np.nan_to_num(parts)
        else:
            opt.step()
        sched.step()
        with torch.no_grad():
            torch._foreach_lerp_(ema_params, net_params, 1 - min(args.ema, (1 + step) / (10 + step)))
        step += 1
        acc += parts
        nacc += 1
        if step % args.log_every == 0:
            if main_proc:
                a = acc / nacc
                dt = (time.time() - tlog) / nacc
                rec = {"step": step} | {k: round(float(v), 5) for k, v in zip(PARTS, a)} | {
                    "gnorm": round(float(gn), 3), "gnorm_dec": round(float(gd), 3), "lr": sched.get_last_lr()[0], "s_per_step": round(dt, 3),
                    "data_wait_s": round(twait / nacc, 3), "peak_gib": round(torch.cuda.max_memory_allocated(dev) / 2**30, 2),
                    "elapsed_s": round(time.time() - t0)}
                with open(log_path, "a") as fh:
                    fh.write(json.dumps(rec) + "\n")
                log.info(f"step {step} loss {rec['loss']:.4f} (L1 {rec['l1']:.4f} LPIPS {rec['lpips']:.4f} lat {rec['lat']:.4f} mot {rec['mot']:.4f} "
                         f"shape {rec['shape']:.4f} [pair {rec['pair']:.3f} prof {rec['prof']:.3f} cos {rec['cos']:.3f}] move {rec['move_ratio']:.3f} dir {rec['dir']:.4f} dircos {rec['dir_cos']:.3f}) gn {rec['gnorm']:.2f}/{rec['gnorm_dec']:.2f} lr {rec['lr']:.2e} | "
                         f"{dt:.3f} s/step (data {rec['data_wait_s']:.3f}) peak {rec['peak_gib']} GiB")
            acc, nacc, tlog, twait = np.zeros(len(PARTS)), 0, time.time(), 0.0
        if args.max_steps_run and step - s_start >= args.max_steps_run:
            break

        if step % args.eval_every == 0 or step == args.steps:
            te = time.time()
            v = evaluate(ema, val, bb, lp, dino, rank, world, dev, base=True)
            vr = evaluate(net, val, bb, lp, None, rank, world, dev, base=False) if args.eval_raw else {}
            v["lpips_rel"] = v["lpips"] / v["freeze_lpips"]
            v["motion_ok"] = v["pix_move_ratio"] >= args.motion_floor
            if main_proc:
                rec = {"step": step, "eval_s": round(time.time() - te)} | {f"val_{k}": x for k, x in v.items()} | {
                    f"raw_{k}": x for k, x in vr.items() if k != "lpips_k"}
                with open(log_path, "a") as fh:
                    fh.write(json.dumps(rec) + "\n")
                log.info(f"VAL step {step}: LPIPS {v['lpips']:.4f} (freeze {v['freeze_lpips']:.4f}, truth {v['truth_lpips']:.4f}) motion "
                         f"{v['pix_move_ratio']:.3f}x real (truth {v['truth_pix_move_ratio']:.3f}) flicker {v['pix_flicker']:.4f} (real "
                         f"{v['real_pix_flicker']:.4f}) FD-DINO {v.get('fd_dino', float('nan')):.2f} (freeze {v.get('freeze_fd_dino', float('nan')):.2f}) | "
                         f"lat err {v['lat_err_deg']:.2f} deg, lat motion {v['lat_move_ratio']:.3f}, |y^|/|y| {v['ynorm_ratio']:.3f}, "
                         f"profile err {v['prof_err_deg']:.2f} deg, shape {v['shape_mse_rel']:.4f}, step cos {v['step_cos']:.3f}, dir {v['dir_deg']:.1f} deg (cos {v['dir_cos']:.3f}) | RAW LPIPS {vr.get('lpips', float('nan')):.4f} "
                         f"motion {vr.get('pix_move_ratio', float('nan')):.3f} lat motion {vr.get('lat_move_ratio', float('nan')):.3f} | {rec['eval_s']} s")
                key = [int(not v["motion_ok"]), v["lpips"]]
                save_weights(osp.join(args.out, "ckpt", "latest.pt"), {"val_metrics": v})
                if args.keep_every and (step % args.keep_every == 0 or step == args.steps):
                    save_weights(osp.join(args.out, "ckpt", f"step{step:06d}.pt"), {"val_metrics": v})  # kept snapshot
                if best is None or key < best["key"]:
                    save_weights(osp.join(args.out, "ckpt", "best.pt"), {"val_metrics": v})
                    best = {"key": key, "step": step, "lpips": v["lpips"], "pix_move_ratio": v["pix_move_ratio"],
                            "lat_move_ratio": v["lat_move_ratio"], "fd_dino": v.get("fd_dino")}
                    json.dump(best, open(osp.join(args.out, "ckpt", "best.json"), "w"), indent=1)
                if args.sample_every_eval:
                    sample_strips(ema, bb, lp, step, dev)
            tlog = time.time()

        if step % args.sync_every == 0 or step == args.steps:
            if main_proc:
                if time.time() - last_ck > 60 * args.ckpt_minutes:
                    FLAGS["save"] = True
                if args.max_minutes and time.time() - t0 > 60 * args.max_minutes:
                    FLAGS["save"] = FLAGS["stop"] = True
                if stop_at and time.time() > stop_at - 60 * args.stop_margin_min:
                    log.info(f"allocation ends {time.strftime('%F %T', time.localtime(stop_at))}: save + exit")
                    FLAGS["save"] = FLAGS["stop"] = True
                for name, kk in (("SAVE", ("save",)), ("STOP", ("save", "stop"))):
                    f = osp.join(args.out, name)
                    if osp.exists(f):
                        os.remove(f)
                        for k_ in kk:
                            FLAGS[k_] = True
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
    if args.render and step >= args.steps:
        keep = {}
        evaluate(ema, val[:args.render] if world == 1 else val, bb, lp, None, 0 if world == 1 else rank, world, dev, base=True, keep=keep)
        if main_proc and keep:
            render(keep, args.out)
            log.info(f"rendered {args.out}/strip.mp4")
    if main_proc and step >= args.steps:
        open(osp.join(args.out, "DONE"), "w").write(json.dumps({"step": step, "best": best}))
        log.info(f"done: best {best}")
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()
    os._exit(0)


if __name__ == "__main__":
    main()
