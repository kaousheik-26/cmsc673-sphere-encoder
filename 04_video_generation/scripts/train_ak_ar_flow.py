"""FrameFlow-AR trainer on Animal Kingdom (autoregressive flow matching, VIBE-style planner + LocDiT head, decoder
trained jointly). Data pipeline, checkpoints, resume, validation metrics and per-eval renders follow
scripts/train_ak_pf.py (FrameNet-PF); see docs/AK_FRAMENET_PF.md, section "FrameFlow-AR (VIBE-style)".

Model (spherevideo/frameflow_ar.py): planner over frames 0..T-1 (teacher forced, optional context-noise augmentation)
-> context c_t per frame; LocDiT head generates frame t+1 from noise given c_t and frame t. One window = one row of the
planner; the head runs on H target frames per window (default all 32) x R tau samples (--head_repeats, default 2).

Loss per micro-batch (y^ = the head's clean estimate of the target frame, z^ = exp_z0(s_k y^), w = tau^aux_tau_pow):
    L = w_flow  mean ||v^ - (y - x0)||^2                                   (flow matching, every head row)
      + w_pix   sum w (L1 + LPIPS)(D(z^), real) / sum w                     (P decoded frames per window, repeat 0)
      + w_lat   sum w [SmoothL1_0.1(z^, z) + mean_tokens(1 - cos)] / sum w  (R4 token loss, every head row)
      + w_traj  L_traj  pairwise geodesic-angle matrix of {z0, z^_k1..z^_kK} vs real / mean real angle^2, pair weight
                min(w_i, w_j) (w_0 = 1)                                      (K frames per window, repeat 0)
      + w_cons  frame-consistency: e_k = s_k (y^_k - y_k) / mean(s), ||e_k - e_{k-1}||^2, weight min(w_k, w_{k-1})
The decoder (D) and the model live in one module wrapped in DDP; the encoder is never used (cached targets).

Data: as train_ak_pf.py, but each item is the FULL 33-frame latent window (teacher forcing) + the JPEG frames of the P
pixel-loss targets. Validation (EMA model, every --eval_every): autoregressive rollout of all 32 frames of the 151 val
windows (1 sample, fixed per-window seeds) -> the train_ak_pf.py metrics, plus diversity = mean geodesic angle between
2 samples (2nd fixed seed) on the first --div_windows val windows. Selection, checkpoints (best / latest / state.pt),
--stop_at, SAVE / STOP files and --sample_every_eval renders are as in train_ak_pf.py.

  torchrun --standalone --nproc_per_node=1 04_video_generation/scripts/train_ak_ar_flow.py --out <run_dir> --batch_size 8 --grad_accum 12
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
from contextlib import nullcontext

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

sys.path.insert(0, osp.dirname(osp.dirname(osp.abspath(__file__))))
sys.path.insert(0, osp.dirname(osp.abspath(__file__)))
from spherevideo.baselines import geo_deg  # noqa: E402
from spherevideo.frameflow_ar import FrameFlowAR  # noqa: E402
from spherevideo.predict import log_map  # noqa: E402

AK = "/fs/gamma-projects/audio/aryanvib/datasets/animal_kingdom"
REPO = osp.dirname(osp.dirname(osp.dirname(osp.abspath(__file__))))  # repository root: sphere/, workspace/, _setup/ (repo-relative paths resolve here)
p = argparse.ArgumentParser()
p.add_argument("--out", required=True)
# data
p.add_argument("--latent_dir", default=f"{AK}/se2_base256_fps8")
p.add_argument("--manifest", default="", help="'' = latent_dir/manifest_final.csv")
p.add_argument("--split_col", default="split")
p.add_argument("--frames_dir", default=f"{AK}/frames256_fps8")
p.add_argument("--videos_dir", default=f"{AK}/dataset")
p.add_argument("--workers", type=int, default=6)
p.add_argument("--T", type=int, default=32)
p.add_argument("--head_frames", type=int, default=0, help="H target frames per window for the head (0 = all T; else one "
               "random frame per block of T/H, a speed / memory option)")
p.add_argument("--K", type=int, default=8, help="frames per window for the trajectory term (stratified over the H)")
p.add_argument("--pix_frames", type=int, default=4, help="P frames per window decoded for the pixel term (stratified over the H; 0 = all H)")
p.add_argument("--min_start", type=int, default=4)
p.add_argument("--jump_mult", type=float, default=3.0)
p.add_argument("--jump_min_deg", type=float, default=15.0)
p.add_argument("--w_dir", type=float, default=0.0, help="direction loss: weighted (1 - cos) between predicted and real displacement from z0 (tangent at z0)")
p.add_argument("--overfit_list", default="", help="with --overfit: JSON list of fixed windows (video_id, shard, offset, f0) to train and validate on")
p.add_argument("--pix_last", type=int, default=0, help="1: pixel term on the last frame (k = T) of every window only")
p.add_argument("--overfit", type=int, default=0, help="N > 0: train AND validate on N fixed train windows")
p.add_argument("--sk_windows", type=int, default=2048)
# network: planner (causal factorised space-time) + LocDiT head
p.add_argument("--width", type=int, default=768, help="planner width")
p.add_argument("--depth", type=int, default=8, help="planner block PAIRS (spatial + causal temporal)")
p.add_argument("--heads", type=int, default=12)
p.add_argument("--patch", type=int, default=1, help="planner token patch (1 = 256 tokens per frame; 2 = 64, ~4x cheaper planner)")
p.add_argument("--head_width", type=int, default=768, help="LocDiT width (= planner context width)")
p.add_argument("--head_depth", type=int, default=6)
p.add_argument("--head_heads", type=int, default=12)
p.add_argument("--pred", default="x", choices=["x", "v"], help="x: head predicts the clean frame, v^ = (y^ - x_tau) / max(1 - tau, xclamp); "
               "v: head predicts the velocity (VIBE's target)")
p.add_argument("--xclamp", type=float, default=0.05)
p.add_argument("--head_residual", type=int, default=1, help="x-pred: y^ = previous frame (rescaled to this horizon) + head output")
p.add_argument("--head_init", default="zero", choices=["zero", "normal"], help="LocDiT output layer init (zero: y^ = previous frame at init)")
p.add_argument("--ctx_fsq", type=int, default=0, help="> 0: VIBE's FSQ bottleneck (this latent dim) on the planner context")
p.add_argument("--fsq_scale", type=int, default=9)
p.add_argument("--grad_ckpt", type=int, default=1, help="activation checkpointing on planner + head blocks (needed for 32-frame windows)")
p.add_argument("--dec_act_ckpt", type=int, default=1, help="activation checkpointing on the decoder blocks")
p.add_argument("--dec_sdpa", default="keep", choices=["keep", "sdpa", "sdpa_fp32", "manual"], help="decoder attention kernel "
               "(keep = checkpoint's sdpa_fp32 = fp32 efficient/math; sdpa = bf16 flash / mem-efficient)")
p.add_argument("--lpips_cl", type=int, default=0, help="channels_last for LPIPS-VGG")
p.add_argument("--compile", type=int, default=0, help="1 = torch.compile every planner / head block; 2 = + every decoder block")
p.add_argument("--static_graph", type=int, default=0, help="DDP static_graph=True")
# flow matching
p.add_argument("--head_repeats", type=int, default=2, help="R tau samples per target frame per step (MAR / DAR diffusion batch multiplier)")
p.add_argument("--tau_mean", type=float, default=-0.5, help="logit-normal tau: mean (tau = 0 noise, 1 data)")
p.add_argument("--tau_std", type=float, default=1.0)
p.add_argument("--tau_uniform", type=float, default=0.15, help="share of rows with tau ~ U[0, 1]")
p.add_argument("--cond_drop", type=float, default=0.1, help="CFG: P(planner context -> learned null) per head row")
p.add_argument("--ctx_noise_p", type=float, default=0.5, help="context-noise augmentation: P(window's context frames noised)")
p.add_argument("--ctx_noise_max", type=float, default=0.3, help="noise std ~ U(0, max) in unit-tangent units (fed to the planner)")
# loss
p.add_argument("--w_flow", type=float, default=1.0)
p.add_argument("--w_pix", type=float, default=1.0)
p.add_argument("--w_lat", type=float, default=0.1)
p.add_argument("--w_traj", type=float, default=0.6)
p.add_argument("--w_cons", type=float, default=0.001)
p.add_argument("--aux_tau_pow", type=float, default=1.0, help="auxiliary terms weighted by tau^pow (0 = unweighted)")
# sampler (validation / renders)
p.add_argument("--sample_steps", type=int, default=30)
p.add_argument("--sampler", default="heun", choices=["heun", "euler"])
p.add_argument("--grid_power", type=float, default=2.0, help="tau grid (i / steps)^power (front-loaded)")
p.add_argument("--guidance", type=float, default=1.5)
p.add_argument("--cfg_zero_star", type=int, default=0, help="VIBE's CFG-Zero* (optimised scale + zero first ~4%% steps)")
p.add_argument("--temp", type=float, default=1.0)
p.add_argument("--infer_ctx_noise", type=float, default=0.0, help="context noise added to generated frames before feeding back")
p.add_argument("--kv_cache", type=int, default=1)
# optimisation
p.add_argument("--batch_size", type=int, default=4, help="windows per GPU per micro-step")
p.add_argument("--grad_accum", type=int, default=1)
p.add_argument("--lr", type=float, default=4e-4, help="planner (+ FSQ)")
p.add_argument("--lr_locdit", type=float, default=4e-4, help="LocDiT head body")
p.add_argument("--lr_head", type=float, default=4e-3, help="LocDiT output layer")
p.add_argument("--lr_dec", type=float, default=1e-5)
p.add_argument("--min_lr_frac", type=float, default=0.0, help="cosine anneal to this fraction at --steps")
p.add_argument("--weight_decay", type=float, default=0.05)
p.add_argument("--warmup", type=int, default=500, help="-1 = 5%% of --steps")
p.add_argument("--steps", type=int, default=30000)
p.add_argument("--ema", type=float, default=0.999)
p.add_argument("--clip", type=float, default=1.0)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--ddp_bf16", type=int, default=0, help="bf16-compress DDP gradients (multi-node)")
# validation / checkpoints
p.add_argument("--eval_every", type=int, default=1000)
p.add_argument("--eval_raw", type=int, default=0, help="also evaluate the raw (non-EMA) model (no FD, no diversity); doubles eval time")
p.add_argument("--val_max", type=int, default=0)
p.add_argument("--val_bs", type=int, default=16, help="windows per rollout batch")
p.add_argument("--div_windows", type=int, default=32, help="diversity: 2nd sample on the first N val windows (0 = off)")
p.add_argument("--eval_seed", type=int, default=0)
p.add_argument("--motion_floor", type=float, default=0.5)
p.add_argument("--fd", type=int, default=1)
p.add_argument("--render", type=int, default=0, help="at the end: strip mp4 + PNG of the first N val windows")
p.add_argument("--sample_every_eval", type=int, default=0, help="1 = after every validation, rank 0 renders the 20 fixed sample "
               "windows (EMA model, one sample each, current decoder) into --sample_out (strips + samples.json; non-fatal)")
p.add_argument("--sample_out", default=osp.join(REPO, "_setup/ucf/page/videos_ak/ar_flow"))
p.add_argument("--sample_showcase", default=osp.join(REPO, "_setup/ucf/paper/review/ak_showcase/showcase.json"))
p.add_argument("--sample_overfit_ref", default="/fs/gamma-projects/audio/aryanvib/ak_runs/pf_overfit/old_ref.json")
p.add_argument("--ckpt_minutes", type=float, default=10.0)
p.add_argument("--sync_every", type=int, default=10)
p.add_argument("--log_every", type=int, default=10)
p.add_argument("--max_minutes", type=float, default=0)
p.add_argument("--stop_at", type=int, default=0)
p.add_argument("--stop_margin_min", type=float, default=10.0)
p.add_argument("--max_steps_run", type=int, default=0, help="stop (no save) after this many steps in this process (smoke tests)")
# SE2 decoder (base SE2, trained jointly)
p.add_argument("--dec_job", default="sphere2-base-imagenet-256px")
p.add_argument("--dec_ckpt", default="ep0299.pth")
p.add_argument("--dec_dev_dir", default="workspace")
args = p.parse_args()
if args.overfit_list and not args.overfit:
    p.error("--overfit_list needs --overfit N")
if args.warmup < 0:
    args.warmup = max(1, int(0.05 * args.steps))
HF = args.head_frames or args.T  # head target frames per window
PF = args.pix_frames or HF  # decoded frames per window
assert args.T % HF == 0 and HF % args.K == 0 and HF % PF == 0, (args.T, HF, args.K, PF)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
log = logging.getLogger("arflow")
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
    u = min(1.0, (s - args.warmup) / max(1, args.steps - args.warmup))
    return args.min_lr_frac + (1 - args.min_lr_frac) * 0.5 * (1 + math.cos(math.pi * u))


# ============================================================================================================ data
def load_data():
    """train videos [{video_id, shard, start (abs row), n, valid: [f0, ...]}], val windows [{video_id, shard, offset, f0}]
    (identical to scripts/train_ak_pf.py)."""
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
    """item (video index, seed) -> z [T+1,N,D] f16 (the whole random-start window), frames uint8 [P,3,H,W] (pixel-loss
    targets), sel [H] (head target indices t in 0..T-1: row t generates frame t+1; one per block of T/H, sorted),
    pix [P] and trj [K] (positions into sel, stratified)."""

    def __init__(self, vids):
        self.vids, self.lat = vids, Lat()

    def __len__(self):
        return len(self.vids)

    def __getitem__(self, item):
        i, seed = item
        v = self.vids[i]
        g = np.random.default_rng(seed)
        f0 = v["valid"][int(g.integers(len(v["valid"])))]
        per, gp, gk = args.T // HF, HF // PF, HF // args.K
        sel = np.arange(HF) * per + g.integers(per, size=HF)
        pix = np.arange(PF) * gp + g.integers(gp, size=PF)
        if args.pix_last:
            sel[-1], pix = args.T - 1, np.array([HF - 1])
        trj = np.arange(args.K) * gk + g.integers(gk, size=args.K)
        z = self.lat.rows(v["shard"], v["start"] + f0 + np.arange(args.T + 1))
        return (z, load_frames(v["video_id"], f0, sel[pix] + 1), torch.from_numpy(sel).long(), torch.from_numpy(pix).long(),
                torch.from_numpy(trj).long())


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


def wmean(v, w):
    return (v * w).sum() / w.sum().clamp_min(1e-8)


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
    """model + decoder in one module (DDP syncs both). forward = training loss for one micro-batch."""

    def __init__(self, net, bb, lp):
        super().__init__()
        self.net, self.dec = net, bb.g.decoder
        self._ext = [bb, lp]  # not submodules (bb holds the decoder already; LPIPS is frozen)

    def forward(self, z, fr, sel, pix, trj):
        """z [B,T+1,N,D] f32, fr [B,P,3,H,W] uint8, sel [B,H], pix [B,P], trj [B,K] (long)."""
        bb, lp = self._ext
        net = self.net
        B, T = z.shape[0], z.shape[1] - 1
        N, D = z.shape[2:]
        H, R, P, K = sel.shape[1], args.head_repeats, pix.shape[1], trj.shape[1]
        dev = z.device
        s_k = net.s_k
        z0, zt = z[:, 0], z[:, 1:]
        bi = torch.arange(B, device=dev)[:, None]
        with torch.autocast("cuda", enabled=False):
            y = net.target(z0, zt)  # [B,T,N,D] unit tangents of frames 1..T
            tau = torch.sigmoid(torch.randn(B, R, H, device=dev) * args.tau_std + args.tau_mean)
            if args.tau_uniform > 0:
                tau = torch.where(torch.rand(B, R, H, device=dev) < args.tau_uniform, torch.rand(B, R, H, device=dev), tau)
            drop = torch.rand(B, R, H, device=dev) < args.cond_drop
            sig = torch.where(torch.rand(B, device=dev) < args.ctx_noise_p, torch.rand(B, device=dev) * args.ctx_noise_max,
                              torch.zeros(B, device=dev))
        o = net.train_rows(z0, y, sel, sig, tau, drop)
        with torch.autocast("cuda", enabled=False):
            yh = o["yh"]  # [B,R,H,N,D]
            l_flow = (o["vh"] - o["v"]).square().mean()
            w = tau.pow(args.aux_tau_pow)  # [B,R,H]
            k = (sel + 1)[:, None].expand(B, R, H).reshape(B, R * H)
            zh = net.to_sphere(z0, yh.view(B, R * H, N, D), k).view(B, R, H, N, D)
            zr = zt[bi, sel]  # [B,H,N,D] real latents of the targets
            zre = zr[:, None].expand(B, R, H, N, D)
            # R4 token loss (SmoothL1 beta 0.1 + per-token (1 - cos)) on every head row, tau-weighted
            l_lat_r = F.smooth_l1_loss(zh, zre, beta=0.1, reduction="none").mean((-2, -1)) + (1 - F.cosine_similarity(zh, zre, dim=-1)).mean(-1)
            l_lat = wmean(l_lat_r, w)
            # trajectory term on K frames (repeat 0): pairwise geodesic angles of {z0, z^_k} vs {z0, z_k}
            zh0, w0 = zh[:, 0], w[:, 0]  # [B,H,N,D], [B,H]
            M = K + 1
            ii, jj = torch.triu_indices(M, M, 1, device=dev)
            up = unit(torch.cat([z0[:, None], zh0[bi, trj]], 1))
            ur = unit(torch.cat([z0[:, None], zr[bi, trj]], 1))
            A_h, A_r = pair_angles(up, ii, jj), pair_angles(ur, ii, jj).detach()
            m2 = A_r.mean(1, keepdim=True).clamp_min(float(s_k[0])).square()  # floor = mean 1-frame angle (static windows)
            wk = torch.cat([torch.ones(B, 1, device=dev), w0[bi, trj]], 1)  # [B,M], z0 is exact
            wpair = torch.minimum(wk[:, ii], wk[:, jj])
            l_traj = wmean((A_h - A_r).square() / m2, wpair)
            # frame consistency over the H sorted target frames (repeat 0)
            sk = s_k[sel]  # [B,H]
            e = (yh[:, 0] - o["y"]) * sk[..., None, None] / s_k.mean()
            dcons = torch.cat([e[:, :1], e[:, 1:] - e[:, :-1]], 1).square().mean((-2, -1))  # [B,H]
            wc = torch.cat([w0[:, :1], torch.minimum(w0[:, 1:], w0[:, :-1])], 1)
            l_cons = wmean(dcons, wc)
            cd = dir_cos(yh[:, 0], o["y"], z0[:, None].expand(B, H, N, D))
            l_dir = wmean(dir_weight(o["y"] * sk[..., None, None]) * (1 - cd), w0)
        # pixel term on P frames per window (repeat 0), through the jointly trained decoder
        zpix = zh0[bi, pix].reshape(B * P, N, D)
        wp = w0[bi, pix].reshape(-1)
        tgt = fr.reshape(B * P, *fr.shape[2:]).float() / 127.5 - 1
        x = bb.decode(zpix, 0.0).float().clamp(-1, 1)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if args.lpips_cl:
                lpv = lp.fn(x.contiguous(memory_format=torch.channels_last), tgt.contiguous(memory_format=torch.channels_last)).view(-1).float()
            else:
                lpv = lp.fn(x, tgt).view(-1).float()
        l1 = wmean((x - tgt).abs().mean((1, 2, 3)), wp)
        lpm = wmean(lpv, wp)
        tot = args.w_flow * l_flow + args.w_pix * (l1 + lpm) + args.w_lat * l_lat + args.w_traj * l_traj + args.w_cons * l_cons + args.w_dir * l_dir
        with torch.no_grad():
            prof = ii == 0
            ang = torch.rad2deg(A_h[:, prof]).mean() / torch.rad2deg(A_r[:, prof]).mean().clamp_min(1e-6)
        return tot, torch.stack([tot.detach(), l_flow.detach(), l1.detach(), lpm.detach(), l_lat.detach(), l_traj.detach(),
                                 l_cons.detach(), ang, tau.mean(), sig.mean(), l_dir.detach(), cd.mean().detach()])


PARTS = ["loss", "flow", "l1", "lpips", "lat", "traj", "cons", "move_ratio", "tau", "ctx_sig", "dir", "dir_cos"]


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


def gens(dev, ids, salt):
    """one CUDA generator per window: the sample of window i depends only on (eval_seed, salt, i)."""
    return [torch.Generator(device=dev).manual_seed(args.eval_seed * 1_000_003 + salt * 100_003 + int(i)) for i in ids]


@torch.no_grad()
def rollout(net, z0, generator):
    """[B,N,D] -> [B,T,N,D] autoregressive sample (sampler flags of this run)."""
    return net.sample(z0.float(), args.T, steps=args.sample_steps, guidance=args.guidance, generator=generator, temp=args.temp,
                      method=args.sampler, power=args.grid_power, ctx_sigma=args.infer_ctx_noise, kv_cache=bool(args.kv_cache),
                      cfg_zero_star=bool(args.cfg_zero_star))


@torch.no_grad()
def evaluate(net, val, bb, lp, dino, rank, world, dev, base=True, keep=None, div=True):
    """AR rollout of all T frames of every val window (one sample, fixed seeds). Metrics as train_ak_pf.evaluate, plus
    diversity (2nd sample on the first --div_windows windows). base: also freeze + decoded-truth (current decoder) and
    FD of freeze. keep: dict -> filled with decoded frames of the first windows (rank 0 only; for renders)."""
    T = args.T
    was = net.training
    net.eval()
    dec = lambda z: torch.cat([bb.decode(z[i:i + 33], 0.0) for i in range(0, z.shape[0], 33)]).float().clamp(-1, 1)
    keys = ["lpips", "flick", "move", "real_move", "real_flick", "n", "freeze_lpips", "truth_lpips", "lat_err", "lat_move",
            "real_lat_move", "ynorm", "rynorm", "prof_err", "shape_mse", "shape_ref", "step_cos", "dir_cos", "dir_deg", "truth_move", "div_n"]
    acc = dict.fromkeys(keys, 0.0)
    acc_k = torch.zeros(3, T, device=dev, dtype=torch.float64)
    acc_div = torch.zeros(2, T, device=dev, dtype=torch.float64)  # sum angle(sample a, sample b), sum real angle from start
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
        wl = [int(v) for v in wi]
        zh = rollout(net, z0, gens(dev, wl, 0))  # [B,T,N,D]
        if div and args.div_windows:
            dm = [b for b in range(B) if wl[b] < args.div_windows]
            if dm:
                zh2 = rollout(net, z0[dm], gens(dev, [wl[b] for b in dm], 1))
                for q, b in enumerate(dm):
                    acc_div[0] += geo_deg(zh[b], zh2[q]).double()
                    acc_div[1] += geo_deg(z0[b:b + 1].expand(T, -1, -1), z[b, 1:]).double()
                    acc["div_n"] += 1
        zr = z0[:, None].expand(B, T, *z0.shape[1:]).reshape(B * T, *z0.shape[1:])
        kr = torch.arange(1, T + 1, device=dev).repeat(B)
        sk = net.s_k[kr - 1].view(-1, 1, 1)
        y = log_map(zr, z[:, 1:].reshape(B * T, *z0.shape[1:])) / sk
        yp = log_map(zr, zh.reshape(B * T, *z0.shape[1:])) / sk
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
        del y, yp, th, tr, dh, dr, zr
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
        dist.all_reduce(acc_div)
    acc = dict(zip(keys, t.tolist()))
    n = max(acc["n"], 1)
    r = {"lpips": acc["lpips"] / n, "pix_flicker": acc["flick"] / n, "real_pix_flicker": acc["real_flick"] / n,
         "pix_move_ratio": float(acc_k[1].sum() / acc_k[2].sum().clamp_min(1e-12)),
         "lat_err_deg": acc["lat_err"] / n, "lat_move_ratio": acc["lat_move"] / max(acc["real_lat_move"], 1e-12),
         "ynorm_ratio": acc["ynorm"] / max(acc["rynorm"], 1e-12), "prof_err_deg": acc["prof_err"] / n,
         "shape_mse_rel": acc["shape_mse"] / max(acc["shape_ref"], 1e-12), "step_cos": acc["step_cos"] / n, "dir_cos": acc["dir_cos"] / n, "dir_deg": acc["dir_deg"] / n,
         "lpips_k": [round(float(v) / n, 4) for v in acc_k[0]], "windows": int(acc["n"])}
    if acc["div_n"] > 0:
        dn = acc["div_n"]
        r["div_deg"] = float(acc_div[0].sum()) / (dn * T)  # mean angle between two samples (deg)
        r["div_rel"] = float(acc_div[0].sum() / acc_div[1].sum().clamp_min(1e-12))  # / mean real angle from frame 0
        r["div_deg_k"] = [round(float(v) / dn, 3) for v in acc_div[0]]
        r["div_windows"] = int(dn)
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
    """20 fixed windows in 4 strips of 5 (as train_ak_pf.py): trainA = the 5 train showcase windows, trainB / trainC = the
    10 windows of the 10-clip overfit test, test = the 5 test showcase windows (display only)."""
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
    """rank 0, after a validation: EMA model (one AR rollout per window, fixed seed per window) + the CURRENT decoder on
    the 20 fixed windows -> <sample_out>/step<NNNNN>_<strip>.mp4 (real frame 0, then 32 decoded generated frames),
    truth_step<NNNNN>_<strip>.mp4, real_<strip>.mp4 (once), rows appended to samples.json. Never raises."""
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
        for si, (name, S) in enumerate(SAMPLES.items()):
            z = S["z"].to(dev).float()
            real_u8 = S["real"]
            real = real_u8.to(dev).float() / 127.5 - 1
            zs = rollout(net, z[:, 0], gens(dev, [10 * si + b for b in range(z.shape[0])], 2))
            rp, rt, lps, tls, errs = [], [], [], [], []
            mv = tmv = rmv = 0.0
            for b in range(z.shape[0]):
                zh = zs[b]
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
        dist.init_process_group("nccl", device_id=dev, timeout=datetime.timedelta(minutes=30))
    main_proc = rank == 0
    if not main_proc:
        log.setLevel(logging.WARNING)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGUSR1, on_signal)
    os.makedirs(osp.join(args.out, "ckpt"), exist_ok=True)
    T = args.T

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
    build = lambda: FrameFlowAR(s_k, width=args.width, depth=args.depth, heads=args.heads, patch=args.patch,
                                head_width=args.head_width, head_depth=args.head_depth, head_heads=args.head_heads,
                                pred=args.pred, head_residual=bool(args.head_residual), head_init=args.head_init,
                                ctx_fsq=args.ctx_fsq, fsq_scale=args.fsq_scale, grad_ckpt=bool(args.grad_ckpt), xclamp=args.xclamp)
    net = build().to(dev)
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
        for blk in list(net.planner.blocks) + list(net.head.blocks):
            blk.compile()  # in place: parameters / state_dict keys unchanged (the EMA copy used for eval is not compiled)
        if args.compile >= 2:
            for blk in decm.blocks:
                blk.compile()

    # parameter groups: planner (+ FSQ) | LocDiT body | LocDiT output layer | decoder
    nodecay = lambda n, q: q.ndim < 2 or "pos" in n or "null" in n
    out_ids = {id(q) for q in net.head.out.parameters()}
    plan = [(n, q) for n, q in net.named_parameters() if not n.startswith("head.")]
    locd = [(n, q) for n, q in net.named_parameters() if n.startswith("head.") and id(q) not in out_ids]
    assert len(plan) + len(locd) + len(out_ids) == len(list(net.parameters()))
    opt = torch.optim.AdamW([{"params": [q for n, q in plan if not nodecay(n, q)], "lr": args.lr, "weight_decay": args.weight_decay},
                             {"params": [q for n, q in plan if nodecay(n, q)], "lr": args.lr, "weight_decay": 0.0},
                             {"params": [q for n, q in locd if not nodecay(n, q)], "lr": args.lr_locdit, "weight_decay": args.weight_decay},
                             {"params": [q for n, q in locd if nodecay(n, q)], "lr": args.lr_locdit, "weight_decay": 0.0},
                             {"params": [net.head.out.weight], "lr": args.lr_head, "weight_decay": args.weight_decay},
                             {"params": [net.head.out.bias], "lr": args.lr_head, "weight_decay": 0.0},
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
    nplan = sum(q.numel() for q in net.planner.parameters()) + (sum(q.numel() for q in net.fsq.parameters()) if net.fsq is not None else 0)
    nhead = sum(q.numel() for q in net.head.parameters())
    ndec = sum(q.numel() for q in dec_params)
    if main_proc:
        json.dump(vars(args) | {"world": world, "s_k": s_k.tolist(), "params": nparam, "params_planner": nplan, "params_head": nhead,
                                "dec_params_trained": ndec, "dec_params_frozen_unused": unused, "data": dinfo},
                  open(osp.join(args.out, "args.json"), "w"), indent=1)
        log.info(f"FrameFlow-AR planner w{args.width} d{args.depth}x2 h{args.heads} p{args.patch} ({nplan / 1e6:.1f}M) + LocDiT "
                 f"w{args.head_width} d{args.head_depth} h{args.head_heads} ({nhead / 1e6:.1f}M) = {nparam / 1e6:.1f}M params, pred={args.pred} "
                 f"residual={args.head_residual}; decoder {ndec / 1e6:.1f}M trained ({len(unused)} unused frozen); global batch "
                 f"{args.batch_size * world * args.grad_accum} windows x H={HF} frames x R={args.head_repeats}; step {step}/{args.steps} (resume #{resumes})")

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
        z, fr, sel, pix, trj = next(data)
        tdata = time.time() - tw
        z = z.to(dev, non_blocking=True).float()
        fr = fr.to(dev, non_blocking=True)
        sel, pix, trj = sel.to(dev, non_blocking=True), pix.to(dev, non_blocking=True), trj.to(dev, non_blocking=True)
        with (model.no_sync() if world > 1 and not sync else nullcontext()):
            tot, parts = model(z, fr, sel, pix, trj)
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
                    "model": "frameflow_ar"} | extra, tmp)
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
                log.info(f"step {step} loss {rec['loss']:.4f} (flow {rec['flow']:.4f} L1 {rec['l1']:.4f} LPIPS {rec['lpips']:.4f} lat {rec['lat']:.4f} "
                         f"traj {rec['traj']:.4f} cons {rec['cons']:.4f} move {rec['move_ratio']:.3f} dir {rec['dir']:.4f} dircos {rec['dir_cos']:.3f} tau {rec['tau']:.3f}) gn {rec['gnorm']:.2f}/{rec['gnorm_dec']:.2f} "
                         f"lr {rec['lr']:.2e} | {dt:.3f} s/step (data {rec['data_wait_s']:.3f}) peak {rec['peak_gib']} GiB")
            acc, nacc, tlog, twait = np.zeros(len(PARTS)), 0, time.time(), 0.0
        if args.max_steps_run and step - s_start >= args.max_steps_run:
            break

        if step % args.eval_every == 0 or step == args.steps:
            te = time.time()
            v = evaluate(ema, val, bb, lp, dino, rank, world, dev, base=True)
            vr = evaluate(net, val, bb, lp, None, rank, world, dev, base=False, div=False) if args.eval_raw else {}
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
                         f"profile err {v['prof_err_deg']:.2f} deg, shape {v['shape_mse_rel']:.4f}, step cos {v['step_cos']:.3f}, dir {v['dir_deg']:.1f} deg (cos {v['dir_cos']:.3f}) | diversity "
                         f"{v.get('div_deg', float('nan')):.2f} deg ({v.get('div_rel', float('nan')):.3f} of real motion) | RAW LPIPS "
                         f"{vr.get('lpips', float('nan')):.4f} motion {vr.get('pix_move_ratio', float('nan')):.3f} | {rec['eval_s']} s")
                key = [int(not v["motion_ok"]), v["lpips"]]
                save_weights(osp.join(args.out, "ckpt", "latest.pt"), {"val_metrics": v})
                if best is None or key < best["key"]:
                    save_weights(osp.join(args.out, "ckpt", "best.pt"), {"val_metrics": v})
                    best = {"key": key, "step": step, "lpips": v["lpips"], "pix_move_ratio": v["pix_move_ratio"],
                            "lat_move_ratio": v["lat_move_ratio"], "fd_dino": v.get("fd_dino"), "div_deg": v.get("div_deg")}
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
        evaluate(ema, val[:args.render] if world == 1 else val, bb, lp, None, 0 if world == 1 else rank, world, dev, base=True,
                 keep=keep, div=False)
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
