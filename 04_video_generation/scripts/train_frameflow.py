"""Train FrameFlow (clip-level flow matching in SE2's latent space) on UCF-101 latents.

  torchrun --nproc_per_node 2 04_video_generation/scripts/train_frameflow.py --out workspace/runs/ff/x [--pre_cache ... --pre_frac 1.0]

Same robustness as train_framenet_ucf.py: auto-resume from <out>/state.pt, save every --ckpt_minutes and on
SIGTERM/SIGUSR1 or <out>/SAVE|STOP, top-k EMA checkpoints by a val metric (HorseRiding val windows only).
"""
import argparse
import json
import logging
import math
import os
import os.path as osp
import signal
import time
from contextlib import nullcontext

import torch
import torch.distributed as dist

from spherevideo.frameflow import FrameFlow
from spherevideo.ucf101 import LatentStore

p = argparse.ArgumentParser()
p.add_argument("--out", required=True)
p.add_argument("--cache", default="workspace/ucf101_cache/fps8_imagenet256")
p.add_argument("--root", default="workspace/datasets/ucf101")
p.add_argument("--classes", nargs="+", default=["HorseRiding"])
p.add_argument("--split", type=int, default=1)
p.add_argument("--val_groups", type=int, nargs="+", default=[8, 9, 10])
p.add_argument("--pre_cache", default="")
p.add_argument("--pre_frac", type=float, default=0.75)
p.add_argument("--pre_device", default="cpu")
p.add_argument("--pre_shard", type=int, default=0, help="each rank loads only classes[rank::world] of the pretraining corpus")
p.add_argument("--init", default="")
p.add_argument("--T", type=int, default=32)
p.add_argument("--flip", type=int, default=1)
p.add_argument("--patch", type=int, default=2)
p.add_argument("--width", type=int, default=512)
p.add_argument("--depth", type=int, default=6, help="number of (spatial, temporal) block pairs")
p.add_argument("--heads", type=int, default=8)
p.add_argument("--dropout", type=float, default=0.0)
p.add_argument("--aug_max", type=float, default=20.0, help="max conditioning-frame noise angle (deg); 0 = off")
p.add_argument("--aug_p", type=float, default=0.5)
p.add_argument("--cond_drop", type=float, default=0.1)
p.add_argument("--tau_mode", default="logit", choices=["logit", "uniform"])
p.add_argument("--noise_rho", type=float, default=0.0, help="fraction of flow-noise variance shared across frames")
p.add_argument("--cons_w", type=float, default=0.0, help="frame-consistency (temporal-difference) loss weight")
p.add_argument("--batch_size", type=int, default=16, help="per GPU")
p.add_argument("--lr", type=float, default=2e-4)
p.add_argument("--min_lr_frac", type=float, default=0.1)
p.add_argument("--weight_decay", type=float, default=0.05)
p.add_argument("--warmup", type=int, default=500)
p.add_argument("--steps", type=int, default=20000)
p.add_argument("--ema", type=float, default=0.999)
p.add_argument("--clip", type=float, default=1.0)
p.add_argument("--eval_every", type=int, default=1000)
p.add_argument("--eval_n", type=int, default=4)
p.add_argument("--eval_steps", type=int, default=20)
p.add_argument("--eval_temps", type=float, nargs="+", default=[1.0, 0.5], help="first one drives selection; others logged as val_t<temp>_*")
p.add_argument("--eval_max_windows", type=int, default=0)
p.add_argument("--select", default="bo", choices=["bo", "single", "fm", "score"])
p.add_argument("--ckpt_minutes", type=float, default=10.0)
p.add_argument("--keep_top", type=int, default=3)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--sync_every", type=int, default=20)
p.add_argument("--max_minutes", type=float, default=0, help="stop (with save) after this many minutes; 0 = off")
p.add_argument("--z0_cache", default="", help="cache with the same row layout whose latent at the window start is the CONDITIONING frame z0 "
               "(train, val, fm_loss), e.g. encoder latents; targets z_1..z_T still come from --cache. '' = z0 from --cache")
p.add_argument("--sk_from_z0", type=int, default=0, help="with --z0_cache: s_k = mean angle(z0_cache[s], cache[s+k]) instead of within --cache")
p.add_argument("--model", default="flow", choices=["flow", "framenet"], help="framenet = same net as a deterministic regressor (x=0, tau=1)")
p.add_argument("--grad_ckpt", type=int, default=0, help="activation checkpointing per STBlock")
p.add_argument("--tau_uniform_frac", type=float, default=0.0, help="share of samples with tau ~ U[0,1] (rest logit-normal); 0 = off")
p.add_argument("--fm_clean", type=int, default=0, help="val fm_loss (eval mode) without condition dropout / aug")
p.add_argument("--device", default="cuda", help="cuda (default, LOCAL_RANK) or e.g. cpu for unit checks")
p.add_argument("--grad_accum", type=int, default=1, help="micro-batches of --batch_size per optimizer step (DDP: no_sync on all but the last); "
               "steps / LR schedule / EMA / logging count optimizer steps")
args = p.parse_args()

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
log = logging.getLogger("ff")
FLAGS = {"save": False, "stop": False}


def on_signal(sig, frame):
    FLAGS["save"] = True
    FLAGS["stop"] = FLAGS["stop"] or sig == signal.SIGTERM


def geo_deg(a, b):
    a, b = a.flatten(1).float(), b.flatten(1).float()
    c = (a / a.norm(dim=1, keepdim=True) - b / b.norm(dim=1, keepdim=True)).norm(dim=1)
    return torch.rad2deg(2 * torch.asin((c / 2).clamp(max=1)))


def lr_at(s):
    if s < args.warmup:
        return (s + 1) / args.warmup
    u = min(1.0, (s - args.warmup) / max(1, args.steps - args.warmup))
    return args.min_lr_frac + (1 - args.min_lr_frac) * 0.5 * (1 + math.cos(math.pi * u))


def clip_sampler(store, T, bs, flip, seed, out_dev, Zc=None):
    """Infinite (z0 [B,N,D], zk [B,T,N,D], mask [B,T]) windows: start uniform over the clip, frames past the end masked.
    Zc: optional conditioning latents (same row layout as store.Z) for z0; default store.Z."""
    r = store.views("train", flip)
    r = r[r[:, 1] >= 2]
    g = torch.Generator(device=store.device).manual_seed(seed)
    ar = torch.arange(1, T + 1, device=store.device)
    while True:
        i = torch.randint(0, r.shape[0], (bs,), device=store.device, generator=g)
        st, ln = r[i, 0], r[i, 1]
        s = (torch.rand(bs, device=store.device, generator=g) * (ln - 1)).long().clamp(max=ln - 2)
        pos = s[:, None] + ar[None]
        mask = pos < ln[:, None]
        idx = st[:, None] + pos.clamp(max=(ln - 1)[:, None])
        z0 = (store.Z if Zc is None else Zc)[st + s]
        zk = store.Z[idx.flatten()].view(bs, T, *store.latent_shape)
        yield (z0.to(out_dev, non_blocking=True).float(), zk.to(out_dev, non_blocking=True).float(), mask.to(out_dev))


def horizon_scale(store, T, Zc=None):
    """s_k = mean angle (rad) between z0 and z_k over train windows (every 1 s) of the target class (z0 from Zc if given)."""
    acc = torch.zeros(2, T + 1, device=store.device, dtype=torch.float64)
    Z0 = store.Z if Zc is None else Zc
    for s, km, _ in store.eval_windows("train", T, 1.0):
        k = torch.arange(1, km + 1, device=store.device)
        a = torch.deg2rad(geo_deg(Z0[s].float().expand(km, *store.latent_shape), store.Z[s + k].float()))
        acc[0].index_add_(0, k, a.double())
        acc[1].index_add_(0, k, torch.ones_like(a, dtype=torch.float64))
    return (acc[0, 1:] / acc[1, 1:].clamp_min(1)).float()


@torch.no_grad()
def evaluate(ff, store, W, T, rank, world, n=4, steps=20, sigma=0.0, guidance=1.0, bs=16, seed=0, temp=1.0, Zc=None):
    """Sample n clips per eval window. Per-horizon sums: single-sample err, best-of-n err (clip-level best),
    predicted motion |z0, z^_k|, real motion |z0, z_k|, latent flicker |z^_k, z^_{k+1}| vs real, counts.
    Zc: conditioning latents for z0 (default store.Z)."""
    ff.eval()
    acc = torch.zeros(7, T + 1, device=store.device, dtype=torch.float64)
    Ws = W[rank::world]
    g = torch.Generator(device=store.device).manual_seed(1000 + seed + rank)
    ar = torch.arange(1, T + 1, device=store.device)
    for i in range(0, len(Ws), bs):
        w = torch.tensor([x[:2] for x in Ws[i:i + bs]], device=store.device)
        s, km = w[:, 0], w[:, 1]
        B = s.shape[0]
        mask = ar[None] <= km[:, None]
        z0 = (store.Z if Zc is None else Zc)[s].float()
        zk = store.Z[(s[:, None] + ar[None].clamp(max=km[:, None])).flatten()].float().view(B, T, *store.latent_shape)
        errs, moves, flick = [], [], []
        for j in range(n):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                zh = ff.sample(z0, T, steps=steps, sigma=sigma, guidance=guidance, generator=g, temp=temp)
            e = geo_deg(zh.flatten(0, 1), zk.flatten(0, 1)).view(B, T)
            errs.append(e)
            if j == 0:
                moves = geo_deg(z0[:, None].expand_as(zh).flatten(0, 1), zh.flatten(0, 1)).view(B, T)
                fl = torch.zeros(B, T, device=store.device)
                fl[:, 1:] = geo_deg(zh[:, :-1].flatten(0, 1), zh[:, 1:].flatten(0, 1)).view(B, T - 1)
                fl[:, 0] = geo_deg(z0, zh[:, 0])
        E = torch.stack(errs)  # [n, B, T]
        m = mask.float()
        clip_err = (E * m).sum(-1) / m.sum(-1)
        best = E[clip_err.argmin(0), torch.arange(B)]
        real_move = geo_deg(z0[:, None].expand_as(zk).flatten(0, 1), zk.flatten(0, 1)).view(B, T)
        rf = torch.zeros(B, T, device=store.device)
        rf[:, 1:] = geo_deg(zk[:, :-1].flatten(0, 1), zk[:, 1:].flatten(0, 1)).view(B, T - 1)
        rf[:, 0] = geo_deg(z0, zk[:, 0])
        for row, val in enumerate((E[0], best, moves, real_move, fl, rf, torch.ones_like(m))):
            acc[row, 1:] += (val * m).sum(0).double()
    if world > 1:
        dist.all_reduce(acc)
    ff.train()
    c = acc[6, 1:].clamp_min(1)
    pk = lambda r: acc[r, 1:] / c
    ratio = pk(2) / pk(3)
    return {"single": float(pk(0).mean()), "bo": float(pk(1).mean()), "move": float(pk(2).mean()), "real_move": float(pk(3).mean()),
            "move_ratio_min": float(ratio.min()), "move_ratio_max": float(ratio.max()),
            "flicker": float(pk(4).mean()), "real_flicker": float(pk(5).mean()),
            "single_k": [round(float(v), 3) for v in pk(0)], "bo_k": [round(float(v), 3) for v in pk(1)],
            "move_k": [round(float(v), 3) for v in pk(2)], "real_move_k": [round(float(v), 3) for v in pk(3)], "windows": len(W)}


@torch.no_grad()
def fm_loss(ff, store, W, T, rank, world, bs=16, Zc=None):
    acc = torch.zeros(2, device=store.device, dtype=torch.float64)
    g = torch.Generator(device=store.device).manual_seed(77 + rank)
    ar = torch.arange(1, T + 1, device=store.device)
    Ws = W[rank::world]
    ff.eval()
    for i in range(0, len(Ws), bs):
        w = torch.tensor([x[:2] for x in Ws[i:i + bs]], device=store.device)
        s, km = w[:, 0], w[:, 1]
        B = s.shape[0]
        zk = store.Z[(s[:, None] + ar[None].clamp(max=km[:, None])).flatten()].float().view(B, T, *store.latent_shape)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            l = ff((store.Z if Zc is None else Zc)[s].float(), zk, ar[None] <= km[:, None], generator=g)
        acc[0] += l.double().sum()
        acc[1] += B
    if world > 1:
        dist.all_reduce(acc)
    ff.train()
    return float(acc[0] / acc[1])


def accum_backward(model, data, accum, ddp):
    """Gradient accumulation over `accum` micro-batches from `data` (grads must be zeroed by the caller): each micro-loss
    is scaled by 1/accum, DDP all-reduces only on the last micro-step (no_sync before). Returns the mean loss (detached)."""
    tot = 0.0
    for a in range(accum):
        z0, zk, mask = next(data)
        with (model.no_sync() if ddp and a < accum - 1 else nullcontext()):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(z0, zk, mask).mean()
            (loss / accum).backward()
        tot = tot + loss.detach() / accum
    return tot


def build(s_k, dropout):
    return FrameFlow(s_k, aug_max=args.aug_max, aug_p=args.aug_p, cond_drop=args.cond_drop, tau_mode=args.tau_mode, noise_rho=args.noise_rho, cons_w=args.cons_w,
                     mode=args.model, tau_uniform_frac=args.tau_uniform_frac, clean_eval=bool(args.fm_clean), grad_ckpt=bool(args.grad_ckpt),
                     patch=args.patch, width=args.width, depth=args.depth, heads=args.heads, dropout=dropout)


def main():
    world = int(os.environ.get("WORLD_SIZE", 1))
    rank = int(os.environ.get("RANK", 0))
    local = int(os.environ.get("LOCAL_RANK", 0))
    if args.device == "cuda":
        torch.cuda.set_device(local)
        dev = torch.device("cuda", local)
    else:  # e.g. cpu for unit checks (single process only)
        dev = torch.device(args.device)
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

    store = LatentStore(args.cache, args.classes, args.root, args.split, tuple(args.val_groups), device=dev)
    T = args.T
    W_val = store.eval_windows("val", T, 1.0)
    if args.eval_max_windows:
        W_val = W_val[::max(1, len(W_val) // args.eval_max_windows)][:args.eval_max_windows]
    Zc = None
    if args.z0_cache:  # conditioning frame from a second cache with the identical row layout (e.g. encoder z0, searched targets)
        zs = LatentStore(args.z0_cache, args.classes, args.root, args.split, tuple(args.val_groups), device=dev)
        assert zs.Z.shape == store.Z.shape, (zs.Z.shape, store.Z.shape)
        assert torch.equal(zs.rows, store.rows), "z0_cache clip table differs from --cache"
        Zc = zs.Z
        del zs
        sk_c = horizon_scale(store, T, Zc).cpu()
        log.info(f"z0 from {args.z0_cache}; s_k(deg) with z0_cache z0 {[round(math.degrees(v), 1) for v in sk_c[::4].tolist()]}"
                 f" ({'used' if args.sk_from_z0 else 'logged only'})")
    s_k = horizon_scale(store, T, Zc if args.sk_from_z0 else None).cpu()
    log.info(f"clips train {store.n_clips('train')} val {store.n_clips('val')} test {store.n_clips('test')}; val windows {len(W_val)}; "
             f"s_k(deg) {[round(math.degrees(v), 1) for v in s_k[::4].tolist()]}; world {world}")

    net = build(s_k, args.dropout).to(dev)
    ema = build(s_k, 0.0).to(dev).requires_grad_(False)
    ema.load_state_dict(net.state_dict())
    decay, no_decay = [], []
    for n_, p_ in net.named_parameters():
        (decay if p_.ndim >= 2 and "pos" not in n_ and "null" not in n_ else no_decay).append(p_)
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": args.weight_decay}, {"params": no_decay, "weight_decay": 0.0}],
                            lr=args.lr, betas=(0.9, 0.99), fused=True)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    step, top, resumes = 0, [], 0
    sp = osp.join(args.out, "state.pt")
    if osp.exists(sp):
        s = torch.load(sp, map_location=dev, weights_only=False)
        net.load_state_dict(s["net"]); ema.load_state_dict(s["ema"]); opt.load_state_dict(s["opt"]); sched.load_state_dict(s["sched"])
        step, top, resumes = s["step"], s["top"], s.get("resumes", 0) + 1
        log.info(f"resumed at step {step} (resume #{resumes})")
    elif args.init:
        ck = torch.load(args.init, map_location=dev, weights_only=False)
        sd = {k: v for k, v in ck["net"].items() if k != "s_k"}  # keep this run's s_k (HorseRiding)
        for m_ in (net, ema):
            r = m_.load_state_dict(sd, strict=False)
            assert set(r.missing_keys) <= {"s_k"} and not r.unexpected_keys, f"--init key mismatch: {r}"
        log.info(f"initialised from {args.init}")
    if main_proc:
        json.dump(vars(args) | {"world": world, "s_k": s_k.tolist()}, open(osp.join(args.out, "args.json"), "w"), indent=1)
        log.info(f"FrameFlow{'' if args.model == 'flow' else '[framenet]'} p{args.patch} w{args.width} d{args.depth}x2: {sum(p.numel() for p in net.parameters()) / 1e6:.2f}M params; "
                 f"global batch {args.batch_size * world * args.grad_accum}; step {step}/{args.steps}")

    seed = args.seed * 100003 + rank * 7919 + step + resumes
    own_bs = args.batch_size
    if args.pre_cache:
        pcls = sorted(d for d in os.listdir(args.pre_cache) if osp.exists(osp.join(args.pre_cache, d, "index.json")))
        pcls = [c for c in pcls if c not in args.classes]
        if args.pre_shard and world > 1:
            pcls = pcls[rank::world]
        pre = LatentStore(args.pre_cache, pcls, args.root, args.split, tuple(args.val_groups), device=args.pre_device)
        n_bad = pre.n_clips("val") + pre.n_clips("test")
        assert n_bad == 0, f"pretraining corpus holds {n_bad} val/test clips"
        nb_pre = int(round(args.batch_size * args.pre_frac))
        own_bs = args.batch_size - nb_pre
        log.info(f"pretraining corpus: {len(pcls)} classes, {pre.n_clips('train')} clips; {nb_pre}/{args.batch_size} per batch")
        g_pre = clip_sampler(pre, T, nb_pre, True, seed + 1, dev) if nb_pre else None
    g_own = clip_sampler(store, T, own_bs, bool(args.flip), seed, dev, Zc) if own_bs else None

    def batches():
        while True:
            parts = [next(g) for g in (g_own, g_pre if args.pre_cache else None) if g is not None]
            yield tuple(torch.cat(x) for x in zip(*parts))
    data = batches()

    model = net
    if world > 1:
        model = torch.nn.parallel.DistributedDataParallel(net, device_ids=[local], broadcast_buffers=False)

    def save_state():
        tmp = sp + ".tmp"
        torch.save({"net": net.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "step": step, "top": top, "resumes": resumes, "args": vars(args)}, tmp)
        os.replace(tmp, sp)

    def save_weights(path, extra):
        tmp = path + ".tmp"
        torch.save({"net": {k: v.half() if v.is_floating_point() and k != "s_k" else v for k, v in ema.state_dict().items()},
                    "args": vars(args), "step": step, "s_k": s_k} | extra, tmp)
        os.replace(tmp, path)

    log_path = osp.join(args.out, "log.jsonl")
    t0, s0, last_ck = time.time(), step, time.time()
    flag = torch.zeros(2, device=dev)
    ema_params, net_params = list(ema.parameters()), list(net.parameters())
    lsum, lcnt = 0.0, 0
    while step < args.steps:
        if args.grad_accum == 1:  # original path, unchanged
            z0, zk, mask = next(data)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(z0, zk, mask).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
        else:
            opt.zero_grad(set_to_none=True)
            loss = accum_backward(model, data, args.grad_accum, world > 1)
        gn = torch.nn.utils.clip_grad_norm_(net.parameters(), args.clip)
        opt.step()
        sched.step()
        with torch.no_grad():
            torch._foreach_lerp_(ema_params, net_params, 1 - min(args.ema, (1 + step) / (10 + step)))
        step += 1
        lsum += loss.item() if step % 10 == 0 else 0.0
        lcnt += 1 if step % 10 == 0 else 0

        if step % args.eval_every == 0 or step == args.steps:
            v = evaluate(ema, store, W_val, T, rank, world, n=args.eval_n, steps=args.eval_steps, temp=args.eval_temps[0], Zc=Zc)
            for tt in args.eval_temps[1:]:
                vt = evaluate(ema, store, W_val, T, rank, world, n=args.eval_n, steps=args.eval_steps, temp=tt, Zc=Zc)
                v.update({f"t{tt:g}_{kk}": vt[kk] for kk in ("single", "bo", "move", "flicker")})
            v["fm"] = fm_loss(ema, store, W_val, T, rank, world, Zc=Zc)
            # score: best-of-n error plus a penalty for motion outside +-20% of real
            v["score"] = v["bo"] + 5.0 * max(0.0, abs(v["move"] / v["real_move"] - 1) - 0.2)
            sel = v[args.select]
            if main_proc:
                rec = {"step": step, "loss": round(lsum / max(lcnt, 1), 5), "gnorm": round(float(gn), 3), "lr": sched.get_last_lr()[0],
                       "steps_per_s": round((step - s0) / (time.time() - t0), 3), "elapsed_s": round(time.time() - t0)} | {f"val_{k}": x for k, x in v.items()}
                lsum, lcnt = 0.0, 0
                with open(log_path, "a") as fh:
                    fh.write(json.dumps(rec) + "\n")
                log.info(f"step {step} loss {rec['loss']:.4f} | val single {v['single']:.3f} bo{args.eval_n} {v['bo']:.3f} fm {v['fm']:.4f} | "
                         f"move {v['move']:.2f}/{v['real_move']:.2f} (ratio {v['move_ratio_min']:.2f}-{v['move_ratio_max']:.2f}) "
                         f"flick {v['flicker']:.2f}/{v['real_flicker']:.2f} | "
                         + " ".join(f"T{tt:g}: s {v[f't{tt:g}_single']:.2f} bo {v[f't{tt:g}_bo']:.2f} mv {v[f't{tt:g}_move']:.1f} fl {v[f't{tt:g}_flicker']:.1f}" for tt in args.eval_temps[1:])
                         + f" | {rec['steps_per_s']} it/s")
                if len(top) < args.keep_top or sel < top[-1]["val"]:
                    path = osp.join(args.out, "ckpt", "top", f"step_{step:08d}.pt")
                    save_weights(path, {"val_metrics": v})
                    top.append({"val": sel, "metric": args.select, "step": step, "path": path})
                    top.sort(key=lambda r: r["val"])
                    for r in top[args.keep_top:]:
                        if osp.exists(r["path"]):
                            os.remove(r["path"])
                    top = top[:args.keep_top]
                    json.dump(top, open(osp.join(args.out, "ckpt", "top.json"), "w"), indent=1)

        if step % args.sync_every == 0 or step == args.steps:
            if main_proc:
                if time.time() - last_ck > 60 * args.ckpt_minutes:
                    FLAGS["save"] = True
                if args.max_minutes and time.time() - t0 > 60 * args.max_minutes:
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
                if main_proc:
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


if __name__ == "__main__":
    main()
