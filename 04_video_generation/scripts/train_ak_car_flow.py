"""FrameFlow-CAR trainer on Animal Kingdom: CHUNKED AUTOREGRESSIVE flow-matching I2V (decoder trained jointly).

Built from scripts/train_ak_pf_flow.py by _setup/car/make_trainer.py: data, decoder fine-tuning, validation metrics,
checkpointing, resume and the per-eval sample renders are the same. The model (spherevideo/frameflow_car.py), the loss
and the sampler differ:
  - one training item = one chunk j (C frames, default 4) of a 33-frame window, with its context (z0 + the n_ctx frames
    before the chunk); the chunk's frames are generated jointly in the tangent plane at the last context frame;
  - noise: Vinayak's rho within a chunk (x0_i = rho e + sqrt(1 - rho^2) e_i; corr rho^2), tau shared by the chunk;
  - context noise augmentation (--ctx_aug_max deg, conditioning input; --ctx_sig_eval at sampling);
  - loss: flow (x-prediction) + the FrameNet-PF terms per chunk (latent, trajectory over [context, chunk], direction,
    consistency) + pixel L1 + LPIPS on --pix_frames of the chunk's frames (0 = all C);
  - sampling: chunk by chunk (8 chunks for T = 32), Heun + CFG on the context; with --rho_clip 1 the shared noise e is
    drawn once per clip (all chunks), else once per chunk.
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
from halfsphere.geometry import exp_map, tangent  # noqa: E402
from spherevideo.baselines import geo_deg  # noqa: E402
from spherevideo.frameflow_car import FrameFlowCAR, ctx_index  # noqa: E402
from spherevideo.frameflow import rand_rotate  # noqa: E402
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
p.add_argument("--head_init", default="normal", choices=["normal", "zero"], help="output head weights N(0, 0.02) (R4) or zero")
p.add_argument("--width", type=int, default=768)
p.add_argument("--depth", type=int, default=8, help="space-time block PAIRS")
p.add_argument("--heads", type=int, default=12)
p.add_argument("--grad_ckpt", type=int, default=0, help="activation checkpointing on the net blocks (memory fallback)")
p.add_argument("--dec_act_ckpt", type=int, default=1, help="activation checkpointing on the decoder blocks")
# chunked AR
p.add_argument("--C", type=int, default=4, help="frames per chunk (generated jointly)")
p.add_argument("--n_ctx", type=int, default=4, help="context frames before the chunk (plus z0)")
p.add_argument("--rho", type=float, default=0.7, help="Vinayak's rho: x0_i = rho e + sqrt(1 - rho^2) e_i (corr rho^2)")
p.add_argument("--rho_clip", type=int, default=1, help="sampling: 1 = one shared e per clip (all chunks), 0 = per chunk")
p.add_argument("--ctx_aug_max", type=float, default=4.0, help="context noise augmentation: max rotation (deg) of the context frames != z0")
p.add_argument("--ctx_aug_p", type=float, default=0.5, help="P(context augmented) per item")
p.add_argument("--ctx_sig_eval", type=float, default=0.0, help="context-noise angle fed at sampling time (deg)")
# flow matching
p.add_argument("--sigma", type=float, default=1.0, help="noise scale: x0 = sigma * P_z0(N(0, I)) (per-element std ~ y's ~1 at 1)")
p.add_argument("--tau_mean", type=float, default=-0.5, help="logit-normal mean (< 0: more weight on low tau)")
p.add_argument("--tau_std", type=float, default=1.0)
p.add_argument("--tau_uniform", type=float, default=0.15, help="share of draws with tau ~ U[0,1] instead")
p.add_argument("--tau_shared", type=int, default=1, help="1 = all K frames of a window share one tau")
p.add_argument("--cond_drop", type=float, default=0.1, help="P(z0 -> learned null) per window (classifier-free guidance)")
p.add_argument("--clamp", type=float, default=0.05, help="floor on (1 - tau) in the velocity-form flow loss")
p.add_argument("--aux_tau", type=int, default=1, help="1 = weight the FrameNet-PF terms by tau (per row; per window = mean tau)")
p.add_argument("--aux_on_dropped", type=int, default=0, help="1 = also apply the FrameNet-PF terms to CFG-dropped windows")
# sampling (validation + renders)
p.add_argument("--sample_steps", type=int, default=50)
p.add_argument("--sampler", default="heun", choices=["heun", "euler"])
p.add_argument("--grid_power", type=float, default=2.0, help="time grid tau_i = (i/N)^p (front-loaded for p > 1)")
p.add_argument("--guidance", type=float, default=1.5, help="CFG scale on z0 (1 = no guidance, half the cost)")
p.add_argument("--eval_seed", type=int, default=0, help="base of the fixed per-window sampling seeds")
p.add_argument("--div_windows", type=int, default=32, help="val windows that get a 2nd sample (diversity, best-of-2)")
p.add_argument("--sample_chunk", type=int, default=256, help="rows per sampler batch (x2 with CFG)")
# speed options
p.add_argument("--pix_frames", type=int, default=4, help="P frames per clip decoded for the pixel term (0 = all K; default 4, "
               "stratified 1 per K/P block); latent + trajectory terms always use all K")
p.add_argument("--dec_sdpa", default="keep", choices=["keep", "sdpa", "sdpa_fp32", "manual"], help="decoder attention kernel "
               "(keep = checkpoint's sdpa_fp32 = fp32 efficient/math; sdpa = bf16 flash / mem-efficient)")
p.add_argument("--lpips_cl", type=int, default=0, help="channels_last for LPIPS-VGG")
p.add_argument("--compile", type=int, default=0, help="1 = torch.compile the predictor; 2 = + every decoder block")
p.add_argument("--compile_eval", type=int, default=0, help="1 = also torch.compile the EMA net (used by validation / samples)")
p.add_argument("--static_graph", type=int, default=0, help="DDP static_graph=True")
# loss
p.add_argument("--w_flow", type=float, default=1.0)
p.add_argument("--w_pix", type=float, default=1.0)
p.add_argument("--w_lat", type=float, default=0.1)
p.add_argument("--w_mot", "--w_cons", dest="w_mot", type=float, default=0.001, help="consistency term")
p.add_argument("--w_shape", "--w_traj", dest="w_shape", type=float, default=0.6, help="w_traj: weight of L_traj (pairwise geodesic-angle matrix MSE / mean real angle^2)")
p.add_argument("--shape_parts", default="1,0,0", help="relative weights of (pairwise L_traj, extra distance profile, step-direction cosine); default L_traj only")
# optimisation
p.add_argument("--batch_size", type=int, default=4, help="windows per GPU per micro-step (x K frames)")
p.add_argument("--grad_accum", type=int, default=1)
p.add_argument("--accum_sync", type=int, default=0, help="all-reduce on every grad-accum micro-step (needed with --static_graph 1, which cannot use no_sync)")
p.add_argument("--lr", type=float, default=1e-4, help="body")
p.add_argument("--lr_head", type=float, default=1e-3)
p.add_argument("--lr_dec", type=float, default=1e-5)
p.add_argument("--min_lr_frac", type=float, default=0.0, help="cosine anneal to min_lr_frac x lr at --steps")
p.add_argument("--weight_decay", type=float, default=0.05)
p.add_argument("--warmup", type=int, default=-1, help="-1 = 5%% of --steps")
p.add_argument("--steps", type=int, default=30000)
p.add_argument("--ema", type=float, default=0.999)
p.add_argument("--clip", type=float, default=1.0)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--ddp_bf16", type=int, default=0, help="bf16-compress DDP gradients (multi-node)")
# validation / checkpoints
p.add_argument("--eval_every", type=int, default=1000)
p.add_argument("--eval_raw", type=int, default=0, help="also evaluate the raw (non-EMA) net (no FD, no diversity); doubles eval time")
p.add_argument("--val_max", type=int, default=0)
p.add_argument("--win_csv", default="", help="searched-latent cache (scripts/ak_search.py): windows.csv in --latent_dir; train = its "
               "train windows (one fixed start each), val = its val windows; replaces the per-video random-start index")
p.add_argument("--init", default="", help="fresh run: load net / ema / decoder weights from this state.pt or ckpt (s_k is recomputed)")
p.add_argument("--dec_init", default="", help="load the decoder from this file's 'dec' (overrides --init's decoder); with --lr_dec 0 it stays frozen")
p.add_argument("--sf_p", type=float, default=0.0, help="self-forcing: fraction of chunks with j > 0 whose context frames (all but z0) "
               "are replaced by the current net's own rollout from z0 (no grad, --sf_steps Euler steps, guidance 1)")
p.add_argument("--sf_steps", type=int, default=2)
p.add_argument("--train_eval", type=int, default=0, help="N > 0: every validation also runs the same metrics on N fixed train windows (train_*)")
p.add_argument("--val_bs", type=int, default=4)
p.add_argument("--motion_floor", type=float, default=0.5)
p.add_argument("--fd", type=int, default=1)
p.add_argument("--render", type=int, default=0, help="at the end: strip mp4 + PNG of the first N val windows")
p.add_argument("--sample_every_eval", type=int, default=0, help="1 = after every validation, rank 0 renders the 20 fixed sample "
               "windows (EMA net + current decoder, one fixed-seed sample each) into --sample_out (failures are logged, non-fatal)")
p.add_argument("--sample_out", default=osp.join(REPO, "_setup/ucf/page/videos_ak/ff_pf"))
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

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
log = logging.getLogger("ffpf")
FLAGS = {"save": False, "stop": False}
MODEL_TAG = "frameflow_car"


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


def samp_kw():
    return dict(steps=args.sample_steps, guidance=args.guidance, grid_power=args.grid_power, method=args.sampler)


# ============================================================================================================ data
def load_data():
    """train videos [{video_id, shard, start (abs row), n, valid: [f0, ...]}], val windows [{video_id, shard, offset, f0}]."""
    global TRAIN_ALL
    if args.win_csv:
        rows = list(csv.DictReader(open(args.win_csv)))
        train = [{"video_id": r["video_id"], "shard": r["shard"], "start": int(r["offset"]) - int(r["f0"]), "n": int(r["f0"]) + args.T + 1,
                  "valid": [int(r["f0"])]} for r in rows if r["split"] == "train"]
        val = sorted(({"video_id": r["video_id"], "shard": r["shard"], "offset": int(r["offset"]), "f0": int(r["f0"])}
                      for r in rows if r["split"] == "val" and int(r["chunk_idx"]) == 0), key=lambda r: r["video_id"])
        if args.val_max:
            val = val[::max(1, len(val) // args.val_max)][:args.val_max]
        assert not ({t["video_id"] for t in train} & {v["video_id"] for v in val})
        TRAIN_ALL = train
        return train, val, {"win_csv": args.win_csv, "train_windows": len(train), "val_windows": len(val)}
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
    """item (video index, seed) -> ctx [1+n_ctx,N,D] f16, chunk [C,N,D] f16, chunk frames uint8 [C,3,H,W], chunk index j."""

    def __init__(self, vids):
        self.vids, self.lat = vids, Lat()

    def __len__(self):
        return len(self.vids)

    def __getitem__(self, item):
        i, seed = item
        v = self.vids[i]
        g = np.random.default_rng(seed)
        f0 = v["valid"][int(g.integers(len(v["valid"])))]
        j = int(g.integers(args.T // args.C))
        ci = ctx_index(j, args.C, args.n_ctx)
        ks = [args.C * j + 1 + q for q in range(args.C)]
        z = self.lat.rows(v["shard"], v["start"] + f0 + np.asarray(ci + ks))
        return z[:len(ci)], z[len(ci):], load_frames(v["video_id"], f0, np.asarray(ks)), torch.tensor(j)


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


# ============================================================================================================ flow helpers
def sample_tau(n, dev):
    """[n] tau: sigmoid(N(tau_mean, tau_std)), a --tau_uniform share replaced by U[0,1] (global CUDA RNG)."""
    t = torch.sigmoid(args.tau_mean + args.tau_std * torch.randn(n, device=dev))
    uni = torch.rand(n, device=dev) < args.tau_uniform
    return torch.where(uni, torch.rand(n, device=dev), t)


def car_rollout(net, z0, wids, rep, dev):
    """generate frames 1..T for z0 [B,N,D] chunk by chunk with FIXED noise per (window id, repeat): the seed depends only
    on (--eval_seed, window id, repeat), never on rank / batch composition, so evals are comparable across steps."""
    gens = [torch.Generator(device=dev).manual_seed(((args.eval_seed * 1009 + rep) * 1_000_003 + w) % (2**63 - 1)) for w in wids]
    shp = tuple(z0.shape[1:])
    draw = lambda n: torch.stack([torch.randn((n, *shp), device=dev, generator=g) for g in gens])
    shared = draw(1) if args.rho_clip else None
    c_own = math.sqrt(max(0.0, 1 - args.rho ** 2))

    def nf(j, a):
        own = draw(net.C)
        sh = shared if shared is not None else draw(1)
        return args.sigma * net.tan(a, args.rho * sh + c_own * own)
    return net.rollout(z0.float(), args.T, nf, sig=args.ctx_sig_eval, **samp_kw())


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

    def forward(self, ctx, tgt, fr, j):
        bb, lp = self._ext
        net = self.net
        B, C = tgt.shape[:2]
        N, D = tgt.shape[2:]
        nc = ctx.shape[1] - 1
        dev = tgt.device
        s_c = net.s_k[:C]
        with torch.autocast("cuda", enabled=False):
            ctx_clean = ctx
            sig = torch.zeros(B, device=dev)
            if args.ctx_aug_max > 0:  # context noise augmentation (never z0; chunk 0's context is all z0)
                on = (torch.rand(B, device=dev) < args.ctx_aug_p) & (j > 0)
                sig = torch.where(on, torch.rand(B, device=dev) * args.ctx_aug_max, sig)
                rot = rand_rotate(ctx[:, 1:].reshape(B * nc, N, D), sig.repeat_interleave(nc))
                ctx = torch.cat([ctx[:, :1], rot.view(B, nc, N, D).to(ctx.dtype)], 1)
            a = ctx[:, -1]  # anchor = last context frame
            ar = a[:, None].expand(B, C, N, D).reshape(B * C, N, D)
            sc = s_c.view(1, C, 1, 1)
            y = log_map(ar, tgt.reshape(B * C, N, D)).view(B, C, N, D) / sc  # unit-scale tangent target
            tau = sample_tau(B, dev)  # one tau per chunk
            x0 = net.noise(a, args.rho, args.sigma)
            t4 = tau.view(B, 1, 1, 1)
            xt = (1 - t4) * x0 + t4 * y
            drop = torch.rand(B, device=dev) < args.cond_drop
        with torch.autocast("cuda", dtype=torch.bfloat16):
            yh = net(ctx, xt, tau, j, sig, drop)
        with torch.autocast("cuda", enabled=False):
            yt = net.tan(a, yh)  # x-prediction projected onto the tangent at the anchor
            xerr = (yt - y).square().mean(dim=(2, 3))  # [B,C]
            l_flow = (xerr / (1 - tau).clamp_min(args.clamp).square()[:, None]).mean()
            keep = torch.ones_like(tau) if args.aux_on_dropped else (~drop).float()
            ww = (tau if args.aux_tau else torch.ones_like(tau)) * keep  # [B] chunk weight of the FrameNet-PF terms
            wr = ww[:, None].expand(B, C).reshape(-1)  # [BC] row weight
            zh = net.to_sphere(a, yt)  # [B,C,N,D] x-prediction on the sphere
            zhr, tgr = zh.reshape(B * C, N, D), tgt.reshape(B * C, N, D).float()
            lat_row = (F.smooth_l1_loss(zhr, tgr, beta=0.1, reduction="none").mean(dim=(1, 2))
                       + (1 - F.cosine_similarity(zhr, tgr, dim=-1).mean(-1)))
            l_lat = (wr * lat_row).mean()
            e = (yt - y) * sc / s_c.mean()
            mot_w = torch.cat([e[:, :1], e[:, 1:] - e[:, :-1]], 1).square().mean(dim=(1, 2, 3))  # [B]
            l_mot = (ww * mot_w).mean()
            # trajectory over [clean context frames 1..nc, chunk]: only pairs that involve a chunk frame
            M = nc + C
            ii, jj = torch.triu_indices(M, M, 1, device=dev)
            sel = jj >= nc
            ii, jj = ii[sel], jj[sel]
            cc = ctx_clean[:, 1:].float()
            up = unit(torch.cat([cc, zh], 1))
            ur = unit(torch.cat([cc, tgt.float()], 1))
            A_h, A_r = pair_angles(up, ii, jj), pair_angles(ur, ii, jj).detach()
            m2 = A_r.mean(1, keepdim=True).clamp_min(float(s_c[0])).square()
            prof = ii == nc - 1  # pairs (anchor, chunk frame) = distance from the anchor
            l_pair = (ww * ((A_h - A_r).square() / m2).mean(1)).mean()
            l_prof = (ww * ((A_h[:, prof] - A_r[:, prof]).square() / m2).mean(1)).mean()
            th, tr = (yt * sc).view(B, C, N * D), (y * sc).view(B, C, N * D)
            dh = torch.cat([th[:, :1], th[:, 1:] - th[:, :-1]], 1)
            dr = torch.cat([tr[:, :1], tr[:, 1:] - tr[:, :-1]], 1)
            nr = dr.norm(dim=-1)
            ok = (nr > 1e-3).float()
            nrs = nr.clamp_min(1e-3)
            cos = (dh * dr).sum(-1) / ((dh.square().sum(-1) + (0.01 * nrs).square()).sqrt() * nrs)
            l_cos = (ww * ((1 - cos) * ok).sum(1) / ok.sum(1).clamp_min(1)).mean()
            l_shape = SP[0] * l_pair + SP[1] * l_prof + SP[2] * l_cos
            cd = dir_cos(yt.reshape(B * C, N, D), y.reshape(B * C, N, D), ar).view(B, C)
            l_dir = (ww[:, None] * dir_weight(y * sc) * (1 - cd)).mean()
        P = args.pix_frames or C
        if P < C:  # one random frame per block of C/P frames of the chunk
            g = C // P
            idx = torch.arange(P, device=dev) * g + torch.randint(0, g, (B, P), device=dev)
            rows = (torch.arange(B, device=dev)[:, None] * C + idx).reshape(-1)
        else:
            rows = torch.arange(B * C, device=dev)
        zpix, tgtp, wp = zhr[rows], fr.reshape(B * C, *fr.shape[2:])[rows].float() / 127.5 - 1, wr[rows]
        x = bb.decode(zpix, 0.0).float().clamp(-1, 1)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if args.lpips_cl:
                lpv = lp.fn(x.contiguous(memory_format=torch.channels_last), tgtp.contiguous(memory_format=torch.channels_last)).view(-1).float()
            else:
                lpv = lp.fn(x, tgtp).view(-1).float()
        l1v = (x - tgtp).abs().mean(dim=(1, 2, 3))
        l1, lpm = (wp * l1v).mean(), (wp * lpv).mean()
        tot = (args.w_flow * l_flow + args.w_pix * (l1 + lpm) + args.w_lat * l_lat + args.w_mot * l_mot
               + args.w_shape * l_shape + args.w_dir * l_dir)
        taur = tau
        with torch.no_grad():
            ang = torch.rad2deg(A_h[:, prof]).mean() / torch.rad2deg(A_r[:, prof]).mean().clamp_min(1e-6)
            diag = [lpv.mean(), lat_row.mean(), xerr.mean(), taur.mean(), y.square().mean().sqrt()]
        return tot, torch.stack([tot.detach(), l_flow.detach(), l1.detach(), lpm.detach(), l_lat.detach(), l_mot.detach(),
                                 l_shape.detach(), l_pair.detach(), l_prof.detach(), l_cos.detach(), ang] + [d.float() for d in diag] + [l_dir.detach(), cd.mean().detach()])


PARTS = ["loss", "flow", "l1", "lpips", "lat", "mot", "shape", "pair", "prof", "cos", "move_ratio",
         "lpips_raw", "lat_raw", "xmse", "tau", "y_rms", "dir", "dir_cos"]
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
def evaluate(net, val, bb, lp, dino, rank, world, dev, base=True, keep=None, div=True):
    """One fixed-seed sample of all T frames of every val window. base: also freeze + decoded-truth (current decoder) and
    FD of freeze. div: a 2nd sample (another fixed seed) on the --div_windows subset -> diversity + best-of-2 error.
    keep: dict -> filled with decoded frames of the first windows (rank 0 only; for renders)."""
    T = args.T
    was = net.training
    net.eval()
    dec = lambda z: torch.cat([bb.decode(z[i:i + 33], 0.0) for i in range(0, z.shape[0], 33)]).float().clamp(-1, 1)
    keys = ["lpips", "flick", "move", "real_move", "real_flick", "n", "freeze_lpips", "truth_lpips", "lat_err", "lat_move",
            "real_lat_move", "ynorm", "rynorm", "prof_err", "shape_mse", "shape_ref", "step_cos", "dir_cos", "dir_deg", "truth_move",
            "div_deg", "div_n", "best2_err", "sub_err", "sub_real_move"]
    acc = dict.fromkeys(keys, 0.0)
    acc_k = torch.zeros(3, T, device=dev, dtype=torch.float64)
    fe = {"gen": [], "real": [], "freeze": []}
    idx = list(range(rank, len(val), world))
    dl = loader(ValSet(val), idx, args.val_bs, min(args.workers, 2))
    pix_move = lambda x: (x[1:T + 1] - x[:1]).abs().mean(dim=(1, 2, 3)) / 2
    M = T + 1
    ii, jj = torch.triu_indices(M, M, 1, device=dev)
    nd = min(args.div_windows, len(val))
    div_set = set(range(0, len(val), max(1, len(val) // max(nd, 1)))[:nd]) if div and nd > 0 else set()
    kT = torch.arange(1, T + 1, device=dev)
    for z, fr, wi in dl:
        z = z.to(dev).float()
        real = fr.to(dev).float() / 127.5 - 1
        B = z.shape[0]
        z0 = z[:, 0]
        ND = z0.shape[1:]
        zr = z0[:, None].expand(B, T, *ND).reshape(B * T, *ND)
        kr = kT.repeat(B)
        zh = car_rollout(net, z0, [int(w) for w in wi], 0, dev)  # [B,T,N,D]
        sk = net.s_k[kr - 1].view(-1, 1, 1)
        y = log_map(zr, z[:, 1:].reshape(B * T, *ND)) / sk
        yp = log_map(zr, zh.reshape(B * T, *ND)) / sk  # the sample as a unit-scale tangent at z0 (metrics only)
        acc["ynorm"] += float(yp.flatten(1).norm(dim=1).sum())  # ||y_sample|| / ||y|| on the tangent at z0 (unit scale)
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
            rlm = float(geo_deg(z0[b:b + 1].expand(T, -1, -1), z[b, 1:]).mean())
            acc["real_lat_move"] += rlm
            if int(wi[b]) in div_set:
                zh2 = car_rollout(net, z0[b:b + 1], [int(wi[b])], 1, dev)[0]
                e1, e2 = float(gd.mean()), float(geo_deg(zh2, z[b, 1:]).mean())
                acc["div_deg"] += float(geo_deg(zh[b], zh2).mean())
                acc["best2_err"] += min(e1, e2)
                acc["sub_err"] += e1
                acc["sub_real_move"] += rlm
                acc["div_n"] += 1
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
                x0f = x[:1].expand(T, -1, -1, -1)
                acc["freeze_lpips"] += float(lp.full(x0f, real[b, 1:]).mean())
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
         "shape_mse_rel": acc["shape_mse"] / max(acc["shape_ref"], 1e-12), "step_cos": acc["step_cos"] / n, "dir_cos": acc["dir_cos"] / n, "dir_deg": acc["dir_deg"] / n,
         "lpips_k": [round(float(v) / n, 4) for v in acc_k[0]], "windows": int(acc["n"])}
    if acc["div_n"] > 0:
        dn = acc["div_n"]
        r |= {"div_deg": acc["div_deg"] / dn, "div_rel": acc["div_deg"] / max(acc["sub_real_move"], 1e-12),
              "best2_lat_err_deg": acc["best2_err"] / dn, "sub_lat_err_deg": acc["sub_err"] / dn, "div_windows": int(dn)}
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
SAMPLES = {}  # lazily filled on rank 0: strip name -> {"windows", "z" [n,33,N,D] f16 CPU, "real" uint8 [n,33,3,H,W]}


def sample_windows():
    """up to 20 fixed windows in 4 strips of 5: trainA = the 5 train showcase windows, trainB / trainC = the 10 windows of
    the 10-clip overfit test (--sample_overfit_ref 'windows' = [video_id, start frame in the video]), test = the 5 test
    showcase windows (display only). A missing showcase / overfit-ref file drops its strips (logged)."""
    blocks = {}
    for sh in sorted(d for d in os.listdir(args.latent_dir) if osp.exists(osp.join(args.latent_dir, d, "index.json"))):
        for v in json.load(open(osp.join(args.latent_dir, sh, "index.json")))["videos"]:
            blocks[v["video_id"]] = (sh, v["start"], v["n_frames"])
    W = lambda vid, f0, wid, desc: {"id": wid, "video_id": vid, "shard": blocks[vid][0], "offset": blocks[vid][1] + int(f0),
                                    "f0": int(f0), "desc": desc}
    strips = {}
    if osp.exists(args.sample_showcase):
        sc = json.load(open(args.sample_showcase))
        show = {s: [W(w["video_id"], w["first_frame"], w["id"], w["desc"]) for w in sc if w["split"] == s] for s in ("train", "test")}
        for s in ("train", "test"):
            for w, raw in zip(show[s], [w for w in sc if w["split"] == s]):
                assert w["offset"] == int(raw["offset"]), (w, raw["offset"])
        strips["trainA"] = show["train"]
    else:
        log.warning(f"sample windows: {args.sample_showcase} missing -> no trainA / test strips")
    if osp.exists(args.sample_overfit_ref):
        ov = [W(vid, f0, f"ov{j:02d}", f"overfit-10 window {j}: {vid} @ frame {f0}")
              for j, (vid, f0) in enumerate(json.load(open(args.sample_overfit_ref))["windows"])]
        strips["trainB"], strips["trainC"] = ov[:5], ov[5:10]
    else:
        log.warning(f"sample windows: {args.sample_overfit_ref} missing -> no trainB / trainC strips")
    if "trainA" in strips:
        strips["test"] = show["test"]
    strips = {k: v for k, v in strips.items() if v}
    if not strips:
        raise RuntimeError("no sample windows available (pass --sample_showcase / --sample_overfit_ref)")
    lat = Lat()
    for name, ws in strips.items():
        for w in ws:
            assert w["f0"] >= 0 and w["f0"] + args.T < blocks[w["video_id"]][2], w
        SAMPLES[name] = {"windows": ws,
                         "z": torch.stack([lat.rows(w["shard"], np.arange(w["offset"], w["offset"] + args.T + 1)) for w in ws]),
                         "real": torch.stack([load_frames(w["video_id"], w["f0"], range(args.T + 1)) for w in ws])}


def write_strip(rows, path):
    """rows: list of uint8 [33,3,256,256] -> (n*256)x256 mp4, 8 fps, h264 yuv420p crf 18, faststart (= ak_ckpt_render.write_strip)."""
    strip = torch.cat(list(rows), dim=3).permute(0, 2, 3, 1).contiguous().numpy()
    tmp = f"{path}.{os.getpid()}.tmp.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{strip.shape[2]}x{strip.shape[1]}",
                    "-framerate", "8", "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", "18", "-pix_fmt", "yuv420p",
                    "-movflags", "+faststart", "-r", "8", tmp], input=strip.tobytes(), check=True)
    os.replace(tmp, path)


@torch.no_grad()
def sample_strips(net, bb, lp, step, dev):
    """rank 0, after a validation: EMA net (one fixed-seed sample of all k = 1..32 of a window) + the CURRENT decoder on
    the fixed sample windows -> <sample_out>/step<NNNNN>_<strip>.mp4 (real frame 0, then 32 decoded samples),
    truth_step<NNNNN>_<strip>.mp4 (decoded encoder latents, current decoder), real_<strip>.mp4 (once), rows appended to
    samples.json. Never raises."""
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
        kT = torch.arange(1, T + 1, device=dev)
        rows_out = []
        for si, (name, S) in enumerate(SAMPLES.items()):
            z = S["z"].to(dev).float()
            real_u8 = S["real"]
            real = real_u8.to(dev).float() / 127.5 - 1
            rp, rt, lps, tls, errs = [], [], [], [], []
            mv = tmv = rmv = 0.0
            for b in range(z.shape[0]):
                z0 = z[b, 0]
                zh = car_rollout(net, z0[None], [1_000_000 + 100 * si + b], 0, dev)[0]  # fixed per (strip, window)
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
                             "real_file": f"real_{name}.mp4", "run": args.out, "model": MODEL_TAG, "sampler": samp_kw()})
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
        dist.init_process_group("nccl", device_id=dev, timeout=datetime.timedelta(minutes=60))
    main_proc = rank == 0
    if not main_proc:
        log.setLevel(logging.WARNING)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGUSR1, on_signal)
    os.makedirs(osp.join(args.out, "ckpt"), exist_ok=True)
    T = args.T
    assert T % args.C == 0 and args.n_ctx >= 1
    assert args.pix_frames == 0 or args.C % args.pix_frames == 0, "C must be a multiple of --pix_frames"

    train, val, dinfo = load_data()
    log.info(f"data {json.dumps(dinfo)}")
    trwin = []
    if args.train_eval:  # fixed train windows, spread over the (sorted) train list, first valid start of each
        for t in train[::max(1, len(train) // args.train_eval)][:args.train_eval]:
            trwin.append({"video_id": t["video_id"], "shard": t["shard"], "offset": t["start"] + t["valid"][0], "f0": t["valid"][0]})
    sp = osp.join(args.out, "state.pt")
    state = None
    if osp.exists(sp):
        state = torch.load(sp, map_location="cpu", weights_only=False)
        if state.get("model") != MODEL_TAG:
            raise SystemExit(f"{sp} is not a {MODEL_TAG} state (model={state.get('model')!r}): use a fresh --out")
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
    build = lambda: FrameFlowCAR(s_k, C=args.C, n_ctx=args.n_ctx, width=args.width, depth=args.depth, heads=args.heads,
                                 grad_ckpt=bool(args.grad_ckpt), head_init=args.head_init)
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
    if args.lr_dec == 0:  # frozen decoder (searched-latent targets): gradients still flow through it to the latents
        decm.requires_grad_(False)
    dec_params = [q for q in decm.parameters() if q.requires_grad]
    if state is not None:
        net.load_state_dict(state["net"]); ema.load_state_dict(state["ema"]); decm.load_state_dict(state["dec"])
    elif args.init:
        ini = torch.load(args.init, map_location="cpu", weights_only=False)
        drop = lambda sd: {k: v for k, v in sd.items() if k != "s_k" and not k.endswith(".s_k")}
        for m_, key in ((net, "net"), (ema, "ema" if "ema" in ini else "net")):
            miss = m_.load_state_dict(drop(ini[key]), strict=False)
            assert not miss.unexpected_keys and all(k.endswith("s_k") for k in miss.missing_keys), miss
        decm.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in ini["dec"].items()})
        log.info(f"init from {args.init} (step {ini.get('step')}); s_k kept from this data")
        del ini
    if state is None and args.dec_init:
        decm.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in torch.load(args.dec_init, map_location="cpu", weights_only=False)["dec"].items()})
        log.info(f"decoder from {args.dec_init}")
    if args.dec_sdpa != "keep":
        for m in decm.modules():
            if hasattr(m, "sdpa_mode"):
                m.sdpa_mode = args.dec_sdpa
    if args.lpips_cl:
        lp.fn.to(memory_format=torch.channels_last)
    if args.compile:
        net.compile()  # in place: parameters / state_dict keys unchanged
        if args.compile >= 2:
            for blk in decm.blocks:
                blk.compile()
    if args.compile_eval:
        ema.compile()

    head = [net.out.weight, net.out.bias]
    hid = {id(q) for q in head}
    decay, no_decay = [], []
    for n_, q in net.named_parameters():
        if id(q) in hid:
            continue
        (decay if q.ndim >= 2 and not any(s in n_ for s in ("pos", "null_c", "jemb")) else no_decay).append(q)
    opt = torch.optim.AdamW([{"params": decay, "lr": args.lr, "weight_decay": args.weight_decay},
                             {"params": no_decay, "lr": args.lr, "weight_decay": 0.0},
                             {"params": [net.out.weight], "lr": args.lr_head, "weight_decay": args.weight_decay},
                             {"params": [net.out.bias], "lr": args.lr_head, "weight_decay": 0.0},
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
        json.dump(vars(args) | {"model": MODEL_TAG, "world": world, "s_k": s_k.tolist(), "params": nparam, "dec_params_trained": ndec,
                                "dec_params_frozen_unused": unused, "data": dinfo}, open(osp.join(args.out, "args.json"), "w"), indent=1)
        log.info(f"FrameFlow-CAR C{args.C} ctx{args.n_ctx} rho {args.rho} (clip {args.rho_clip}) ctx_aug {args.ctx_aug_max} deg w{args.width} d{args.depth} h{args.heads} head_init={args.head_init}: {nparam / 1e6:.1f}M params; "
                 f"decoder {ndec / 1e6:.1f}M trained ({len(unused)} unused frozen); global batch {args.batch_size * world * args.grad_accum} "
                 f"chunks x C={args.C}; tau logitN({args.tau_mean}, {args.tau_std}) + {args.tau_uniform} U, shared={args.tau_shared}; "
                 f"sigma {args.sigma}; cond_drop {args.cond_drop}; sampler {samp_kw()}; step {step}/{args.steps} (resume #{resumes})")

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
    else:
        torch.manual_seed(args.seed * 100 + rank + 1000 * resumes)  # tau / noise / CFG-drop streams differ per rank

    @torch.no_grad()
    def self_forced_ctx(ctx, jc):
        """context of a random --sf_p share of the chunks with j > 0 -> frames of the net's own rollout from their z0."""
        sel = (jc > 0) & (torch.rand(jc.shape[0], device=dev) < args.sf_p)
        if not bool(sel.any()):
            return ctx
        idx = sel.nonzero().squeeze(1)
        z0 = ctx[idx, 0].float()
        jm = int(jc[idx].max())
        shared = torch.randn((len(idx), 1, *z0.shape[1:]), device=dev)
        nf = lambda j_, a_: net.noise(a_, args.rho, args.sigma, shared=shared)
        was = net.training
        net.eval()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            gen = net.rollout(z0, args.C * jm, nf, sig=0.0, steps=args.sf_steps, guidance=1.0, grid_power=args.grid_power, method="euler")
        net.train(was)
        frames = torch.cat([z0[:, None], gen.float()], 1)
        new = ctx.clone()
        for r, b in enumerate(idx.tolist()):
            new[b] = frames[r, ctx_index(int(jc[b]), args.C, args.n_ctx)].to(new.dtype)
        return new

    def micro_step(sync):
        tw = time.time()
        ctx, tgt, fr, jc = next(data)
        tdata = time.time() - tw
        ctx = ctx.to(dev, non_blocking=True).float()
        tgt = tgt.to(dev, non_blocking=True).float()
        fr = fr.to(dev, non_blocking=True)
        jc = jc.to(dev, non_blocking=True)
        if args.sf_p > 0:
            ctx = self_forced_ctx(ctx, jc)
        with (model.no_sync() if world > 1 and not sync and not args.accum_sync else nullcontext()):
            tot, parts = model(ctx, tgt, fr, jc)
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
                    "consumed_total": step * args.grad_accum * args.batch_size * world, "args": vars(args),
                    "model": MODEL_TAG}, tmp)
        os.replace(tmp, sp)

    def save_weights(path, extra):
        tmp = path + ".tmp"
        h = lambda sd: {k: v.half() if v.is_floating_point() and k != "s_k" else v for k, v in sd.items()}
        torch.save({"net": h(ema.state_dict()), "dec": h(decm.state_dict()), "args": vars(args), "step": step, "s_k": s_k,
                    "model": MODEL_TAG, "sampler": samp_kw()} | extra, tmp)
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
                log.info(f"step {step} loss {rec['loss']:.4f} (flow {rec['flow']:.4f} xmse {rec['xmse']:.4f} | tau-weighted: L1 {rec['l1']:.4f} "
                         f"LPIPS {rec['lpips']:.4f} lat {rec['lat']:.4f} mot {rec['mot']:.5f} shape {rec['shape']:.4f} | raw LPIPS "
                         f"{rec['lpips_raw']:.4f} lat {rec['lat_raw']:.4f} move {rec['move_ratio']:.3f} dir {rec['dir']:.4f} dircos {rec['dir_cos']:.3f} tau {rec['tau']:.3f} "
                         f"|y| {rec['y_rms']:.3f}) gn {rec['gnorm']:.2f}/{rec['gnorm_dec']:.2f} lr {rec['lr']:.2e} | "
                         f"{dt:.3f} s/step (data {rec['data_wait_s']:.3f}) peak {rec['peak_gib']} GiB")
            acc, nacc, tlog, twait = np.zeros(len(PARTS)), 0, time.time(), 0.0
        if args.max_steps_run and step - s_start >= args.max_steps_run:
            break

        if step % args.eval_every == 0 or step == args.steps:
            te = time.time()
            v = evaluate(ema, val, bb, lp, dino, rank, world, dev, base=True)
            vr = evaluate(net, val, bb, lp, None, rank, world, dev, base=False, div=False) if args.eval_raw else {}
            v["lpips_rel"] = v["lpips"] / v["freeze_lpips"]
            v["motion_ok"] = v["pix_move_ratio"] >= args.motion_floor
            vt = evaluate(ema, trwin, bb, lp, None, rank, world, dev, base=True, div=False) if trwin else {}
            if main_proc:
                rec = {"step": step, "eval_s": round(time.time() - te)} | {f"val_{k}": x for k, x in v.items()} | {
                    f"raw_{k}": x for k, x in vr.items() if k != "lpips_k"} | {f"train_{k}": x for k, x in vt.items()}
                with open(log_path, "a") as fh:
                    fh.write(json.dumps(rec) + "\n")
                log.info(f"VAL step {step}: LPIPS {v['lpips']:.4f} (freeze {v['freeze_lpips']:.4f}, truth {v['truth_lpips']:.4f}) motion "
                         f"{v['pix_move_ratio']:.3f}x real (truth {v['truth_pix_move_ratio']:.3f}) flicker {v['pix_flicker']:.4f} (real "
                         f"{v['real_pix_flicker']:.4f}) FD-DINO {v.get('fd_dino', float('nan')):.2f} (freeze {v.get('freeze_fd_dino', float('nan')):.2f}) | "
                         f"lat err {v['lat_err_deg']:.2f} deg, lat motion {v['lat_move_ratio']:.3f}, |y|/|y_real| {v['ynorm_ratio']:.3f}, "
                         f"profile err {v['prof_err_deg']:.2f} deg, shape {v['shape_mse_rel']:.4f}, step cos {v['step_cos']:.3f}, dir {v['dir_deg']:.1f} deg (cos {v['dir_cos']:.3f}) | "
                         f"diversity {v.get('div_deg', float('nan')):.2f} deg ({v.get('div_rel', float('nan')):.3f}x real motion), "
                         f"best-of-2 err {v.get('best2_lat_err_deg', float('nan')):.2f} (1 sample {v.get('sub_lat_err_deg', float('nan')):.2f}) "
                         f"on {v.get('div_windows', 0)} windows | RAW LPIPS {vr.get('lpips', float('nan')):.4f} "
                         f"motion {vr.get('pix_move_ratio', float('nan')):.3f} | TRAIN LPIPS {vt.get('lpips', float('nan')):.4f} "
                         f"(freeze {vt.get('freeze_lpips', float('nan')):.4f}, truth {vt.get('truth_lpips', float('nan')):.4f}) motion "
                         f"{vt.get('pix_move_ratio', float('nan')):.3f} | {rec['eval_s']} s")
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
