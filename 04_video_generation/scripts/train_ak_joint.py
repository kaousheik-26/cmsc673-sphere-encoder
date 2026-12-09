"""FrameFlow-Joint trainer (spherevideo/frameflow_joint.py) on WildlifeVid's Animal Kingdom clips, searched SE2 latents.

Flow loss only (x-prediction, rotation noising on the sphere); decoder frozen and used only for evaluation.
GPU-count independent: fixed --global_batch (accumulation = global / (per-GPU batch x world)); progress, LR warmup, eval
and checkpoints are driven by samples_seen; the data order is one seeded global permutation per epoch, consumed from
position samples_seen, so a 4-GPU and an 8-GPU run follow the same trajectory and resume each other's latest.pt.
Checkpoint: <out>/latest.pt (atomic) every --ckpt_minutes and on SIGTERM / SIGUSR1 / --stop_at; auto-resume.

  torchrun --nproc_per_node=4 04_video_generation/scripts/train_ak_joint.py --out <dir>   (same command on any number of GPUs / restarts)
"""
import argparse
import csv
import datetime
import json
import logging
import math
import os
import os.path as osp
import random
import signal
import subprocess
import sys
import time
from contextlib import nullcontext

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

VID = osp.dirname(osp.dirname(osp.abspath(__file__)))  # <repo>/04_video_generation: spherevideo/, halfsphere/, scripts/
REPO = osp.dirname(VID)  # repository root: sphere/, workspace/, _setup/ (repo-relative paths resolve here)
sys.path.insert(0, REPO)
sys.path.insert(0, VID)
sys.path.insert(0, osp.join(VID, "scripts"))
from spherevideo.frameflow_joint import FrameFlowJoint, rotate, sample_angle, sph, sphere_noise

AR = "/fs/gamma-projects/audio/aryanvib/datasets/animal_kingdom_ar"
p = argparse.ArgumentParser()
p.add_argument("--out", required=True)
p.add_argument("--latent_dir", default=f"{AR}/search_wv17", help="searched latents (ak_search_items.py output)")
p.add_argument("--items", default="", help="default <latent_dir>/items_out.csv")
p.add_argument("--windows", default=f"{AR}/se2_wv17/windows_spec.csv")
p.add_argument("--frames_dir", default=f"{AR}/frames256_fps8")
p.add_argument("--dec_job", default="sphere2-base-imagenet-256px")
p.add_argument("--dec_ckpt", default="ep0299.pth")
p.add_argument("--dec_dev_dir", default="workspace")
p.add_argument("--dec_state", default="/fs/gamma-projects/audio/aryanvib/ak_runs/search_v1/decoder.pt")
p.add_argument("--subset", type=int, default=0, help="N > 0: train (and evaluate) on N fixed train windows only (overfit check)")
# model
p.add_argument("--T", type=int, default=16)
p.add_argument("--width", type=int, default=768)
p.add_argument("--depth", type=int, default=8)
p.add_argument("--heads", type=int, default=12)
p.add_argument("--grad_ckpt", type=int, default=1)
# flow
p.add_argument("--rho", type=float, default=0.7)
p.add_argument("--angle_shift", type=float, default=0.55, help="logit-normal shift of the training angle (0.55 -> median 57 deg)")
p.add_argument("--angle_scale", type=float, default=1.0)
p.add_argument("--cond_drop", type=float, default=0.1)
# optimisation (all schedules in samples)
p.add_argument("--global_batch", type=int, default=64)
p.add_argument("--batch_size", type=int, default=8, help="per-GPU micro-batch")
p.add_argument("--lr", type=float, default=1e-4)
p.add_argument("--weight_decay", type=float, default=0.01)
p.add_argument("--warmup_samples", type=int, default=64_000)
p.add_argument("--total_samples", type=int, default=100_000_000)
p.add_argument("--ema", type=float, default=0.999)
p.add_argument("--clip", type=float, default=1.0)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--workers", type=int, default=4)
# eval / checkpoints
p.add_argument("--eval_every", type=int, default=160_000, help="samples between cheap evals")
p.add_argument("--big_eval_every", type=int, default=640_000, help="samples between best-of-4 evals")
p.add_argument("--eval_windows", type=int, default=64, help="fixed windows per split for the cheap eval")
p.add_argument("--spread_windows", type=int, default=8)
p.add_argument("--seeds", type=int, default=4)
p.add_argument("--sample_steps", type=int, default=30)
p.add_argument("--guidance", type=float, default=1.0)
p.add_argument("--ckpt_minutes", type=float, default=20.0)
p.add_argument("--stop_at", type=int, default=0, help="unix time: save + exit before it")
p.add_argument("--stop_margin_min", type=float, default=8.0)
args, _unk = p.parse_known_args()

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
log = logging.getLogger(__name__)
N, D = 256, 384
FLAGS = {"save": False, "stop": False}


def on_signal(sig, frame):
    FLAGS["save"] = True
    FLAGS["stop"] = True


def worker_ignore_signals(_):
    """DataLoader workers ignore SIGTERM / SIGUSR1 / SIGINT: the main process catches them, saves, then shuts the workers down."""
    for sg in (signal.SIGTERM, signal.SIGUSR1, signal.SIGINT):
        signal.signal(sg, signal.SIG_IGN)


def slurm_end_time():
    jid = os.environ.get("SLURM_JOB_ID")
    if not jid:
        return 0
    try:
        e = subprocess.run(["squeue", "-j", jid, "-h", "-o", "%e"], capture_output=True, text=True, timeout=30).stdout.strip()
        return int(datetime.datetime.fromisoformat(e).timestamp())
    except Exception:
        return 0


# ================================================================================================================ data
def load_windows():
    items = {r["key"]: r for r in csv.DictReader(open(args.items or osp.join(args.latent_dir, "items_out.csv")))}
    out = {"train": [], "val": [], "test": []}
    for w in csv.DictReader(open(args.windows)):
        clip, start = items[w["video_id"]], items[f"{w['video_id']}@{w['f0']}"]
        f0 = int(w["f0"])
        out[w["split"]].append({"video_id": w["video_id"], "f0": f0, "identity": w["identity"],
                                "clip_shard": clip["shard"], "clip_row": int(clip["offset"]) + f0,  # row of frame f0 in the clip item
                                "start_shard": start["shard"], "start_row": int(start["offset"])})
    return out


class Lat:
    def __init__(self):
        self.mm = {}

    def rows(self, shard, idx):
        if shard not in self.mm:
            path = osp.join(args.latent_dir, shard, "latents.f16")
            self.mm[shard] = np.memmap(path, dtype=np.float16, mode="r", shape=(osp.getsize(path) // (N * D * 2), N, D))
        return torch.from_numpy(np.ascontiguousarray(self.mm[shard][np.asarray(idx)]))


def window_latents(lat, w):
    """[T+1,N,D] f16: frame 0 = standalone (causal) search of the start frame, frames 1..T = the clip's smoothed search."""
    z0 = lat.rows(w["start_shard"], [w["start_row"]])
    zs = lat.rows(w["clip_shard"], np.arange(w["clip_row"] + 1, w["clip_row"] + args.T + 1))
    return torch.cat([z0, zs])


class TrainSet(torch.utils.data.Dataset):
    def __init__(self, wins):
        self.wins, self.lat = wins, Lat()

    def __len__(self):
        return len(self.wins)

    def __getitem__(self, i):
        return window_latents(self.lat, self.wins[i])


class EvalSet(torch.utils.data.Dataset):
    def __init__(self, wins):
        self.wins, self.lat = wins, Lat()

    def __len__(self):
        return len(self.wins)

    def __getitem__(self, i):
        from ak_frames import load_window
        w = self.wins[i]
        return window_latents(self.lat, w), load_window(w["video_id"], w["f0"], range(args.T + 1), root=args.frames_dir), i


class GlobalBatchSampler(torch.utils.data.Sampler):
    """micro-batches for this rank from ONE global stream: position p -> perm_{p // n}[p % n], perm_e = permutation(seed, e).
    Optimizer step k consumes positions [start + k G, start + (k+1) G); micro-step m of rank r takes the slice
    [m world b + r b, ... + b) of it. Independent of world size given G; resumes exactly from samples_seen."""

    def __init__(self, n, rank, world, b, G, seed, start):
        assert G % (world * b) == 0, f"global batch {G} not divisible by world {world} x batch {b}"
        self.n, self.rank, self.world, self.b, self.G, self.seed, self.start = n, rank, world, b, G, seed, start
        self.perms = {}

    def idx(self, pos):
        e = pos // self.n
        if e not in self.perms:
            self.perms = {e: np.random.default_rng((self.seed, e)).permutation(self.n)}
        return int(self.perms[e][pos % self.n])

    def __iter__(self):
        pos = self.start
        accum = self.G // (self.world * self.b)
        while True:
            for m in range(accum):
                o = pos + m * self.world * self.b + self.rank * self.b
                yield [self.idx(o + j) for j in range(self.b)]
            pos += self.G

    def __len__(self):
        return 2 ** 62


# ================================================================================================================ eval
def geo_deg(a, b):
    a, b = a.float().flatten(-2), b.float().flatten(-2)
    c = (a * b).sum(-1) / (a.norm(dim=-1) * b.norm(dim=-1)).clamp_min(1e-12)
    return torch.rad2deg(torch.acos(c.clamp(-1, 1)))


@torch.no_grad()
def evaluate(net, wins, bb, lp, rank, world, dev, big=False, tag="val"):
    """cheap: one fixed-seed sample per window -> LPIPS / freeze / truth / motion ratio / flicker (+ per-frame LPIPS);
    seed spread on the first --spread_windows windows (--seeds samples, mean pairwise angle per frame index).
    big: best-of---seeds LPIPS on every window."""
    T = args.T
    was = net.training
    net.eval()
    dec = lambda z: torch.cat([bb.decode(z[i:i + 17], 0.0) for i in range(0, z.shape[0], 17)]).float().clamp(-1, 1)
    acc = torch.zeros(9, device=dev, dtype=torch.float64)  # lp, freeze, truth, gen_step, real_step, flick, real_flick, n, best
    lpk = torch.zeros(T, device=dev, dtype=torch.float64)
    spread = torch.zeros(T, device=dev, dtype=torch.float64)
    nspread = torch.zeros(1, device=dev, dtype=torch.float64)
    idx = list(range(rank, len(wins), world))
    dl = torch.utils.data.DataLoader(torch.utils.data.Subset(EvalSet(wins), idx), batch_size=4, num_workers=2, worker_init_fn=worker_ignore_signals)
    for z, fr, wi in dl:
        z = z.to(dev).float()
        real = fr.to(dev).float() / 127.5 - 1
        B = z.shape[0]
        nseed = args.seeds if big else 1
        samples = []
        for s in range(nseed):
            gens = [torch.Generator(device=dev).manual_seed(1_000_003 * s + int(w)) for w in wi]
            outs = [net.sample(z[b:b + 1, 0], steps=args.sample_steps, guidance=args.guidance, rho=args.rho, generator=gens[b]) for b in range(B)]
            samples.append(torch.cat(outs))  # [B,T,N,D]
        for b in range(B):
            xt = dec(z[b, 1:])
            x0 = dec(z[b, :1])
            best = None
            for s, zs in enumerate(samples):
                x = dec(zs[b])
                L = lp.full(x, real[b, 1:])
                if s == 0:
                    acc[0] += float(L.mean())
                    lpk += L.double()
                    acc[3] += float(geo_deg(torch.cat([z[b, :1], zs[b, :-1]]), zs[b]).mean())
                    acc[5] += float((torch.cat([x0, x])[1:] - torch.cat([x0, x])[:-1]).abs().mean() / 2)
                best = float(L.mean()) if best is None else min(best, float(L.mean()))
            acc[8] += best
            acc[1] += float(lp.full(x0.expand(T, -1, -1, -1), real[b, 1:]).mean())
            acc[2] += float(lp.full(xt, real[b, 1:]).mean())
            acc[4] += float(geo_deg(z[b, :-1], z[b, 1:]).mean())
            acc[6] += float((real[b, 1:] - real[b, :-1]).abs().mean() / 2)
            acc[7] += 1
        for b in range(B):  # seed spread on the first windows
            if int(wi[b]) < args.spread_windows:
                ss = [net.sample(z[b:b + 1, 0], steps=args.sample_steps, guidance=args.guidance, rho=args.rho,
                                 generator=torch.Generator(device=dev).manual_seed(77 + 1009 * s))[0] for s in range(args.seeds)]
                pair = [geo_deg(ss[i], ss[j]) for i in range(len(ss)) for j in range(i + 1, len(ss))]
                spread += torch.stack(pair).mean(0).double()
                nspread += 1
    if world > 1:
        for t in (acc, lpk, spread, nspread):
            dist.all_reduce(t)
    n = max(float(acc[7]), 1.0)
    r = {f"{tag}_lpips": float(acc[0]) / n, f"{tag}_freeze_lpips": float(acc[1]) / n, f"{tag}_truth_lpips": float(acc[2]) / n,
         f"{tag}_motion_ratio": float(acc[3] / acc[4].clamp_min(1e-9)), f"{tag}_flicker": float(acc[5]) / n,
         f"{tag}_real_flicker": float(acc[6]) / n, f"{tag}_lpips_k": [round(float(v) / n, 4) for v in lpk],
         f"{tag}_spread_deg_k": [round(float(v), 3) for v in (spread / nspread.clamp_min(1))], f"{tag}_windows": int(n)}
    if big:
        r[f"{tag}_best{args.seeds}_lpips"] = float(acc[8]) / n
    net.train(was)
    return r


# ================================================================================================================ main
def main():
    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGUSR1, on_signal)
    world = int(os.environ.get("WORLD_SIZE", 1))
    rank = int(os.environ.get("RANK", 0))
    local = int(os.environ.get("LOCAL_RANK", 0))
    dev = torch.device("cuda", local)
    torch.cuda.set_device(dev)
    if world > 1:
        dist.init_process_group("nccl", device_id=dev, timeout=datetime.timedelta(minutes=60))
    main_proc = rank == 0
    os.makedirs(args.out, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    W = load_windows()
    train = W["train"]
    if args.subset:
        train = train[::max(1, len(train) // args.subset)][:args.subset]
    g = random.Random(1234)
    ev_train = train[::max(1, len(train) // args.eval_windows)][:args.eval_windows]
    ev_val = W["val"][::max(1, len(W["val"]) // args.eval_windows)][:args.eval_windows]
    accum = args.global_batch // (args.batch_size * world)
    assert accum >= 1 and accum * args.batch_size * world == args.global_batch, "global batch must be a multiple of batch x world"
    if main_proc:
        log.info(f"data: train {len(train)} windows ({len({w['identity'] for w in train})} identities), val {len(W['val'])}, test {len(W['test'])} | "
                 f"global batch {args.global_batch} = {world} GPUs x {args.batch_size} x accum {accum}")

    net = FrameFlowJoint(T=args.T, width=args.width, depth=args.depth, heads=args.heads, grad_ckpt=bool(args.grad_ckpt)).to(dev)
    ema = FrameFlowJoint(T=args.T, width=args.width, depth=args.depth, heads=args.heads).to(dev).requires_grad_(False)
    ema.load_state_dict(net.state_dict())
    decay, no_decay = [], []
    for n_, q in net.named_parameters():
        (decay if q.ndim >= 2 and not any(s in n_ for s in ("pos", "null")) else no_decay).append(q)
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": args.weight_decay}, {"params": no_decay, "weight_decay": 0.0}],
                            lr=args.lr, betas=(0.9, 0.95), fused=True)
    samples_seen, best = 0, None
    lp_path = osp.join(args.out, "latest.pt")
    rng_state = None
    if osp.exists(lp_path):
        st = torch.load(lp_path, map_location="cpu", weights_only=False)
        net.load_state_dict(st["net"])
        ema.load_state_dict(st["ema"])
        opt.load_state_dict(st["opt"])
        samples_seen, best = st["samples_seen"], st.get("best")
        rng_state = st.get("rng")
        if main_proc:
            log.info(f"resumed {lp_path}: {samples_seen} samples (saved with world {st.get('world')}, now {world})")
        del st
    nparam = sum(q.numel() for q in net.parameters())
    if main_proc:
        json.dump(vars(args) | {"params": nparam, "world": world}, open(osp.join(args.out, "args.json"), "w"), indent=1)
        log.info(f"FrameFlow-Joint T{args.T} w{args.width} d{args.depth}: {nparam / 1e6:.1f}M params, rho {args.rho}, angle shift {args.angle_shift}, "
                 f"cond_drop {args.cond_drop}, lr {args.lr}, ema {args.ema}")
    model = torch.nn.parallel.DistributedDataParallel(net, device_ids=[local]) if world > 1 else net

    # frozen decoder + LPIPS (evaluation only)
    from halfsphere.backbone import SE2Backbone
    from halfsphere.metrics import HalfLPIPS
    bb = SE2Backbone.from_checkpoint(args.dec_job, ckpt_fname=args.dec_ckpt, dev_dir=args.dec_dev_dir, device=dev, compute_dtype=torch.bfloat16)
    bb.g.encoder = None
    if args.dec_state:
        sd = torch.load(args.dec_state, map_location="cpu", weights_only=False)["dec"]
        bb.g.decoder.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in sd.items()}, strict=True)
    bb.g.requires_grad_(False).eval()
    for m in bb.g.decoder.modules():
        if hasattr(m, "sdpa_mode"):
            m.sdpa_mode = "sdpa"
    lp = HalfLPIPS(dev)
    lp.fn.requires_grad_(False)

    sampler = GlobalBatchSampler(len(train), rank, world, args.batch_size, args.global_batch, args.seed, samples_seen)
    data = iter(torch.utils.data.DataLoader(TrainSet(train), batch_sampler=sampler, num_workers=args.workers, pin_memory=True,
                                            persistent_workers=True, prefetch_factor=4, worker_init_fn=worker_ignore_signals))
    if rng_state is not None and len(rng_state) == world:
        torch.cuda.set_rng_state(rng_state[rank]["cuda"].cpu(), dev)
        torch.set_rng_state(rng_state[rank]["cpu"].cpu())
    else:
        torch.manual_seed(args.seed * 1000 + rank + samples_seen % 100_000)

    stop_at = args.stop_at or slurm_end_time()
    log_path = osp.join(args.out, "log.jsonl")

    def lr_at(s):
        return args.lr * min(1.0, (s + 1) / max(1, args.warmup_samples))

    def save(extra=None):
        mine = {"cuda": torch.cuda.get_rng_state(dev), "cpu": torch.get_rng_state()}
        allr = [None] * world
        if world > 1:
            dist.all_gather_object(allr, mine)
        else:
            allr = [mine]
        if main_proc:
            tmp = lp_path + ".tmp"
            torch.save({"net": net.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(), "samples_seen": samples_seen,
                        "epoch": samples_seen / len(train), "best": best, "rng": allr, "world": world, "args": vars(args),
                        "model": "frameflow_joint"} | (extra or {}), tmp)
            os.replace(tmp, lp_path)
            log.info(f"saved {lp_path} at {samples_seen} samples")

    def save_weights(path, extra):
        if main_proc:
            tmp = path + ".tmp"
            torch.save({"net": {k: v.half() if v.is_floating_point() else v for k, v in ema.state_dict().items()}, "samples_seen": samples_seen,
                        "args": vars(args), "model": "frameflow_joint"} | extra, tmp)
            os.replace(tmp, path)

    def run_eval(big):
        nonlocal best
        te = time.time()
        r = {"samples": samples_seen, "step": samples_seen // args.global_batch}
        r |= evaluate(ema, ev_train, bb, lp, rank, world, dev, big=big, tag="train")
        r |= evaluate(ema, ev_val, bb, lp, rank, world, dev, big=big, tag="val")
        r["eval_s"] = round(time.time() - te)
        if main_proc:
            with open(log_path, "a") as fh:
                fh.write(json.dumps(r) + "\n")
            log.info(f"EVAL {samples_seen} samples: TRAIN LPIPS {r['train_lpips']:.4f} (freeze {r['train_freeze_lpips']:.4f}, truth {r['train_truth_lpips']:.4f}"
                     f"{', best-of-%d %.4f' % (args.seeds, r['train_best%d_lpips' % args.seeds]) if big else ''}) motion {r['train_motion_ratio']:.3f} | "
                     f"VAL LPIPS {r['val_lpips']:.4f} (freeze {r['val_freeze_lpips']:.4f}, truth {r['val_truth_lpips']:.4f}"
                     f"{', best-of-%d %.4f' % (args.seeds, r['val_best%d_lpips' % args.seeds]) if big else ''}) motion {r['val_motion_ratio']:.3f} | "
                     f"spread k=1,8,16 {r['val_spread_deg_k'][0]:.2f} {r['val_spread_deg_k'][len(r['val_spread_deg_k']) // 2 - 1]:.2f} {r['val_spread_deg_k'][-1]:.2f} deg | {r['eval_s']} s")
            os.makedirs(osp.join(args.out, "ckpt"), exist_ok=True)
            save_weights(osp.join(args.out, "ckpt", "last_eval.pt"), {"eval": r})
            key = r["val_best%d_lpips" % args.seeds] if big else None
            if big and (best is None or key < best):
                best = key
                save_weights(osp.join(args.out, "ckpt", "best.pt"), {"eval": r})

    if samples_seen == 0:
        run_eval(big=False)
    t0, last_ck, tlog = time.time(), time.time(), time.time()
    accl, nacc = 0.0, 0
    flag = torch.zeros(2, device=dev)
    while samples_seen < args.total_samples:
        for gq in opt.param_groups:
            gq["lr"] = lr_at(samples_seen)
        tot = 0.0
        for m in range(accum):
            z = next(data).to(dev, non_blocking=True).float()
            z0, zc = z[:, 0], z[:, 1:]
            B = z.shape[0]
            a = sample_angle(B, dev, args.angle_shift, args.angle_scale)
            e = sphere_noise(zc, args.rho)
            za = rotate(zc, e, a)
            drop = torch.rand(B, device=dev) < args.cond_drop
            with (model.no_sync() if world > 1 and m < accum - 1 else nullcontext()):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    zh = model(z0, za, a, drop)
                loss = (zh.float() - zc).square().mean()
                (loss / accum).backward()
            tot += float(loss) / accum
        gn = torch.nn.utils.clip_grad_norm_(net.parameters(), args.clip)
        opt.step()
        opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            torch._foreach_lerp_(list(ema.parameters()), list(net.parameters()), 1 - args.ema)
        prev = samples_seen
        samples_seen += args.global_batch
        accl += tot
        nacc += 1
        step = samples_seen // args.global_batch
        if main_proc and step % 20 == 0:
            el = time.time() - tlog
            log.info(f"step {step} ({samples_seen} samples, epoch {samples_seen / len(train):.2f}) loss {accl / nacc:.5f} gn {float(gn):.2f} "
                     f"lr {lr_at(samples_seen):.2e} | {el / 20:.3f} s/step, {20 * args.global_batch / el:.0f} samples/s")
            with open(log_path, "a") as fh:
                fh.write(json.dumps({"samples": samples_seen, "step": step, "loss": accl / nacc, "gn": float(gn), "s_per_step": el / 20}) + "\n")
            accl, nacc, tlog = 0.0, 0, time.time()
        if samples_seen // args.big_eval_every > prev // args.big_eval_every:
            run_eval(big=True)
        elif samples_seen // args.eval_every > prev // args.eval_every:
            run_eval(big=False)
        flag.zero_()
        if FLAGS["save"] or time.time() - last_ck > 60 * args.ckpt_minutes:
            flag[0] = 1
        if FLAGS["stop"] or os.path.exists(osp.join(args.out, "STOP")) or (stop_at and time.time() > stop_at - 60 * args.stop_margin_min):
            flag[1] = 1
        if world > 1:
            dist.all_reduce(flag)
        if flag[0] > 0 or flag[1] > 0:
            save()
            last_ck = time.time()
            FLAGS["save"] = False
        if flag[1] > 0:
            if main_proc:
                log.info("stop requested: saved, exiting")
                try:
                    os.remove(osp.join(args.out, "STOP"))
                except FileNotFoundError:
                    pass
            break
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
