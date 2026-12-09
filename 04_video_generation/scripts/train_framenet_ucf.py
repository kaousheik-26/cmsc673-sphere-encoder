"""FrameNet image-to-video on UCF-101 latents (cache from scripts/ucf101_encode.py). Single GPU or DDP (torchrun).

Task: given the SE2 latent of one frame z_s, predict z_{s+k} for k = 1..H (H = horizon steps at the cache fps).
Training samples random clips/views (incl. flips), starts and horizons from the train split; model selection
uses the group-disjoint val split only (the test split is never touched here - see scripts/eval_framenet_ucf.py).

Robustness: resumes from <out>/state.pt automatically; saves state every --ckpt_minutes and on SIGTERM/SIGUSR1
(SLURM preemption / walltime), or when <out>/SAVE | <out>/STOP appear. Ranks agree on save/stop by all-reduce,
so DDP never deadlocks on a one-sided exit. Keeps the --keep_top best EMA checkpoints by val error in ckpt/top/.

  torchrun --standalone --nproc_per_node=4 04_video_generation/scripts/train_framenet_ucf.py --out workspace/runs/ucf_hr/main
"""
import argparse
import json
import logging
import math
import os
import os.path as osp
import signal
import time

import torch
import torch.distributed as dist

from halfsphere.geometry import exp_map, tangent
from spherevideo.baselines import MeanShrink, ShrinkResidual, fit_alpha
# (old per-frame flow removed; FrameFlow now lives in scripts/train_frameflow.py)
from spherevideo.framenet import FrameNet, sphere_loss
from spherevideo.ucf101 import LatentStore

p = argparse.ArgumentParser()
p.add_argument("--out", required=True)
p.add_argument("--cache", default="workspace/ucf101_cache/fps8_imagenet256")
p.add_argument("--root", default="workspace/datasets/ucf101")
p.add_argument("--classes", nargs="+", default=["HorseRiding"])
p.add_argument("--split", type=int, default=1)
p.add_argument("--pre_cache", default="", help="extra training corpus (e.g. other classes, train groups only)")
p.add_argument("--pre_classes", nargs="+", default=["all"])
p.add_argument("--pre_frac", type=float, default=0.75, help="fraction of each batch drawn from --pre_cache")
p.add_argument("--init", default="", help="initialise weights (EMA) from a checkpoint; ignored when resuming")
p.add_argument("--val_groups", type=int, nargs="+", default=[8, 9, 10])
p.add_argument("--horizon", type=int, default=32, help="max k in frames (32 at 8 fps = 4 s)")
p.add_argument("--flip", type=int, default=1)
p.add_argument("--src_noise_deg", type=float, default=0.0, help="train-time geodesic jitter on z_src, angle ~ U(0, max)")
p.add_argument("--reverse_p", type=float, default=0.0, help="prob. of swapping src/tgt (time reversal)")
p.add_argument("--model", default="framenet", choices=["framenet", "flow"])
p.add_argument("--flow_scale", type=float, default=0.35)
p.add_argument("--flow_steps", type=int, default=25)
p.add_argument("--base", default="z0", choices=["z0", "shrink"], help="exp-map base: z0 (FrameNet) or the mean-shrink prediction (residual)")
p.add_argument("--arch", default="transformer", choices=["transformer", "mlp"])
p.add_argument("--width", type=int, default=384)
p.add_argument("--depth", type=int, default=4)
p.add_argument("--heads", type=int, default=6)
p.add_argument("--dropout", type=float, default=0.0)
p.add_argument("--loss", default="cos", choices=["cos", "geo"])
p.add_argument("--batch_size", type=int, default=64, help="per GPU")
p.add_argument("--lr", type=float, default=3e-4)
p.add_argument("--min_lr_frac", type=float, default=0.05)
p.add_argument("--weight_decay", type=float, default=0.05)
p.add_argument("--beta2", type=float, default=0.99)
p.add_argument("--warmup", type=int, default=1000)
p.add_argument("--steps", type=int, default=20000)
p.add_argument("--ema", type=float, default=0.999)
p.add_argument("--clip", type=float, default=1.0)
p.add_argument("--amp", type=int, default=1)
p.add_argument("--compile", type=int, default=0)
p.add_argument("--eval_every", type=int, default=1000)
p.add_argument("--eval_start_every_s", type=float, default=1.0)
p.add_argument("--eval_train_clips", type=int, default=40)
p.add_argument("--ckpt_minutes", type=float, default=10.0)
p.add_argument("--keep_top", type=int, default=3)
p.add_argument("--snapshot_every", type=int, default=0, help="also keep raw snapshots every N steps (0 = off)")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--sync_every", type=int, default=20)
args = p.parse_args()

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
log = logging.getLogger("ucf")
FLAGS = {"save": False, "stop": False}


def on_signal(sig, frame):
    FLAGS["save"] = True
    FLAGS["stop"] = FLAGS["stop"] or sig == signal.SIGTERM


def geo_deg(a, b):
    a, b = a.flatten(1).float(), b.flatten(1).float()
    c = (a / a.norm(dim=1, keepdim=True) - b / b.norm(dim=1, keepdim=True)).norm(dim=1)
    return torch.rad2deg(2 * torch.asin((c / 2).clamp(max=1)))


def jitter(z, max_deg, g=None):
    th = torch.deg2rad(torch.rand(z.shape[0], device=z.device) * max_deg)
    u = tangent(z, torch.randn_like(z))
    L = z[0].numel()
    u = u * (th * math.sqrt(L) / u.flatten(1).norm(dim=1).clamp_min(1e-12)).view(-1, *([1] * (z.ndim - 1)))
    return exp_map(z, u)


def lr_at(s):
    if s < args.warmup:
        return (s + 1) / args.warmup
    u = min(1.0, (s - args.warmup) / max(1, args.steps - args.warmup))
    return args.min_lr_frac + (1 - args.min_lr_frac) * 0.5 * (1 + math.cos(math.pi * u))


def build_pairs(store, split, H, max_clips=0, seed=0):
    """Fixed eval pairs (src_idx, tgt_idx, k) over eval windows; optionally a fixed random subset of clips."""
    W = store.eval_windows(split, H, args.eval_start_every_s)
    if max_clips:
        ids = sorted({w[2] for w in W})
        g = torch.Generator().manual_seed(seed)
        keep = {ids[i] for i in torch.randperm(len(ids), generator=g)[:max_clips].tolist()}
        W = [w for w in W if w[2] in keep]
    P = [(s, s + k, k) for s, km, _ in W for k in range(1, km + 1)]
    return torch.tensor(P, dtype=torch.long, device=store.device)


@torch.no_grad()
def evaluate(net, store, P, H, rank, world, bs=512):
    """Per-horizon mean geodesic error (deg) of net and of freeze; sharded over ranks, summed by all-reduce."""
    net.eval()
    acc = torch.zeros(5, H + 1, device=store.device, dtype=torch.float64)  # model, freeze, count, |pred move|, 
    Ps = P[rank::world]
    for i in range(0, Ps.shape[0], bs):
        s, t, k = Ps[i:i + bs].unbind(1)
        z0, zt = store.Z[s].float(), store.Z[t].float()
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bool(args.amp)):
            zp = net(z0, k.float() / H)
        acc[0].index_add_(0, k, geo_deg(zp, zt).double())
        acc[1].index_add_(0, k, geo_deg(z0, zt).double())
        acc[2].index_add_(0, k, torch.ones_like(k, dtype=torch.float64))
        acc[3].index_add_(0, k, geo_deg(z0, zp).double())
    if world > 1:
        dist.all_reduce(acc)
    net.train()
    n = acc[2, 1:].clamp_min(1)
    m, f = acc[0, 1:] / n, acc[1, 1:] / n
    return {"err": float(m.mean()), "freeze": float(f.mean()), "move": float((acc[3, 1:] / n).mean()), "err_k": [round(float(v), 3) for v in m],
            "freeze_k": [round(float(v), 3) for v in f], "pairs": int(acc[2].sum())}


@torch.no_grad()
def flow_val_loss(ff, store, P, H, rank, world, bs=256):
    ff.eval()
    g = torch.Generator(device=store.device).manual_seed(1234 + rank)
    acc = torch.zeros(2, device=store.device, dtype=torch.float64)
    Ps = P[rank::world]
    for i in range(0, Ps.shape[0], bs):
        s, t, k = Ps[i:i + bs].unbind(1)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bool(args.amp)):
            l = ff(store.Z[s].float(), store.Z[t].float(), k.float() / H, generator=g)
        acc[0] += l.double().sum()
        acc[1] += l.shape[0]
    if world > 1:
        dist.all_reduce(acc)
    ff.train()
    return float(acc[0] / acc[1])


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

    store = LatentStore(args.cache, args.classes, args.root, args.split, tuple(args.val_groups), device=dev)
    H = args.horizon
    P_val = build_pairs(store, "val", H)
    P_tr = build_pairs(store, "train", H, max_clips=args.eval_train_clips)
    log.info(f"clips train {store.n_clips('train')} val {store.n_clips('val')} test {store.n_clips('test')}; "
             f"eval pairs val {P_val.shape[0]} train-subset {P_tr.shape[0]}; world {world}")

    kw = dict(token_dim=store.latent_shape[-1], n_tokens=store.latent_shape[-2], width=args.width, depth=args.depth, heads=args.heads)
    if args.model == "flow":
        net = FrameFlow(scale=args.flow_scale, dropout=args.dropout, **kw).to(dev)
        ema = FrameFlow(scale=args.flow_scale, dropout=0.0, **kw).to(dev).requires_grad_(False)
    else:
        net = FrameNet(arch=args.arch, dropout=args.dropout, **kw).to(dev)
        ema = FrameNet(arch=args.arch, dropout=0.0, **kw).to(dev).requires_grad_(False)
    ema.load_state_dict(net.state_dict())
    decay, no_decay = [], []
    for n_, p_ in net.named_parameters():
        (decay if p_.ndim >= 2 and not n_.endswith("pos") else no_decay).append(p_)
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": args.weight_decay}, {"params": no_decay, "weight_decay": 0.0}],
                            lr=args.lr, betas=(0.9, args.beta2), fused=True)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    step, top, resumes = 0, [], 0
    sp = osp.join(args.out, "state.pt")
    if osp.exists(sp):
        s = torch.load(sp, map_location=dev, weights_only=False)
        net.load_state_dict(s["net"]); ema.load_state_dict(s["ema"]); opt.load_state_dict(s["opt"]); sched.load_state_dict(s["sched"])
        step, top, resumes = s["step"], s["top"], s.get("resumes", 0) + 1
        log.info(f"resumed at step {step} (resume #{resumes})")
    if args.init and not osp.exists(sp):
        ck = torch.load(args.init, map_location=dev, weights_only=False)
        net.load_state_dict(ck["net"]); ema.load_state_dict(ck["net"])
        log.info(f"initialised from {args.init}")
    if main_proc:
        json.dump(vars(args) | {"world": world}, open(osp.join(args.out, "args.json"), "w"), indent=1)
        log.info(f"FrameNet {args.arch} w{args.width} d{args.depth}: {sum(p.numel() for p in net.parameters()) / 1e6:.2f}M params; "
                 f"global batch {args.batch_size * world}; step {step}/{args.steps}")

    seed = args.seed * 100003 + rank * 7919 + step + resumes
    if args.pre_cache:
        pcls = sorted(d for d in os.listdir(args.pre_cache) if osp.exists(osp.join(args.pre_cache, d, "index.json"))) \
            if args.pre_classes == ["all"] else args.pre_classes
        pcls = [c for c in pcls if c not in args.classes]
        pre = LatentStore(args.pre_cache, pcls, args.root, args.split, tuple(args.val_groups), device=dev)
        n_bad = pre.n_clips("val") + pre.n_clips("test")
        assert n_bad == 0, f"pretraining corpus holds {n_bad} val/test clips"
        nb_pre = int(round(args.batch_size * args.pre_frac))
        log.info(f"pretraining corpus: {len(pcls)} classes, {pre.n_clips('train')} clips, {pre.Z.shape[0]} latents; {nb_pre}/{args.batch_size} per batch")
        g_pre = pre.sampler("train", H, nb_pre, flip=True, seed=seed + 1)
        g_own = store.sampler("train", H, args.batch_size - nb_pre, flip=bool(args.flip), seed=seed)

        def mixed():
            while True:
                a, b = next(g_pre), next(g_own)
                a = (*a[:3], a[3] + len(store.classes))
                yield tuple(torch.cat([x, y]) for x, y in zip(a, b))
        batches = mixed()
    else:
        batches = store.sampler("train", H, args.batch_size, flip=bool(args.flip), seed=seed)

    shrink_ck = {}
    if args.base == "shrink":
        assert len(args.classes) == 1, "--base shrink supports one target class"
        mu_own = store.class_means("train")
        alpha = fit_alpha(store, mu_own[0], H)
        mu_all = torch.cat([mu_own, pre.class_means("train")]) if args.pre_cache else mu_own
        shrink = MeanShrink(mu_all, alpha, H).to(dev)
        shrink_ck = {"shrink": {"mu": mu_own.cpu(), "alpha": alpha.cpu()}}
        log.info(f"base = mean-shrink residual; alpha_k {[round(float(a), 2) for a in alpha[1::4]]}")
        core, ema_eval = ShrinkResidual(net, shrink), ShrinkResidual(ema, shrink)
    elif args.model == "flow":
        core, ema_eval = net, SamplePredictor(ema, args.flow_steps, n=1)
        ema_mean4 = SamplePredictor(ema, args.flow_steps, n=4)
    else:
        core, ema_eval = net, ema
    model = core
    if args.compile:
        model = torch.compile(core)
    if world > 1:
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[local], broadcast_buffers=False)

    def save_state():
        tmp = sp + ".tmp"
        torch.save({"net": net.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "step": step, "top": top, "resumes": resumes, "args": vars(args)}, tmp)
        os.replace(tmp, sp)

    def save_weights(path, extra):
        tmp = path + ".tmp"
        torch.save({"net": ema.state_dict(), "raw": net.state_dict(), "args": vars(args), "step": step} | shrink_ck | extra, tmp)
        os.replace(tmp, path)

    log_path = osp.join(args.out, "log.jsonl")
    t0, s0, last_ck = time.time(), step, time.time()
    flag = torch.zeros(2, device=dev)
    ema_params, net_params = list(ema.parameters()), list(net.parameters())
    while step < args.steps:
        z0, zt, k, c = next(batches)
        if args.reverse_p > 0:
            r = (torch.rand(z0.shape[0], device=dev) < args.reverse_p).view(-1, 1, 1)
            z0, zt = torch.where(r, zt, z0), torch.where(r, z0, zt)
        if args.src_noise_deg > 0:
            z0 = jitter(z0, args.src_noise_deg)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bool(args.amp)):
            if args.model == "flow":
                loss = model(z0, zt, k.float() / H).mean()
            else:
                zp = model(z0, k.float() / H, c) if args.base == "shrink" else model(z0, k.float() / H)
        if args.model != "flow":
            loss = (sphere_loss(zp.float(), zt) if args.loss == "cos" else torch.deg2rad(geo_deg(zp, zt))).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(net.parameters(), args.clip)
        opt.step()
        sched.step()
        with torch.no_grad():
            torch._foreach_lerp_(ema_params, net_params, 1 - min(args.ema, (1 + step) / (10 + step)))
        step += 1

        if step % args.eval_every == 0 or step == args.steps:
            v = evaluate(ema_eval, store, P_val, H, rank, world)
            tr = evaluate(ema_eval, store, P_tr, H, rank, world)
            sel = v["err"]
            if args.model == "flow":
                v["fm"] = flow_val_loss(ema, store, P_val, H, rank, world)
                v["err_mean4"] = evaluate(ema_mean4, store, P_val, H, rank, world)["err"]
                sel = v["fm"]
            if main_proc:
                rec = {"step": step, "loss": round(loss.item(), 6), "gnorm": round(float(gn), 3), "lr": sched.get_last_lr()[0],
                       "val_err": v["err"], "val_freeze": v["freeze"], "val_move": v["move"], "val_fm": v.get("fm"), "val_err_mean4": v.get("err_mean4"), "train_err": tr["err"], "train_freeze": tr["freeze"],
                       "val_err_k": v["err_k"], "steps_per_s": round((step - s0) / (time.time() - t0), 2), "elapsed_s": round(time.time() - t0)}
                with open(log_path, "a") as fh:
                    fh.write(json.dumps(rec) + "\n")
                extra = f" | fm {v['fm']:.4f} mean4 {v['err_mean4']:.3f}" if args.model == "flow" else ""
                log.info(f"step {step} loss {loss.item():.5f} | val {v['err']:.3f} (freeze {v['freeze']:.3f}, move {v['move']:.2f}){extra} | train {tr['err']:.3f} "
                         f"(freeze {tr['freeze']:.3f}) | {rec['steps_per_s']} it/s")
                if len(top) < args.keep_top or sel < top[-1]["val_err"]:
                    path = osp.join(args.out, "ckpt", "top", f"step_{step:08d}.pt")
                    save_weights(path, {"val": v, "train_subset": tr})
                    top.append({"val_err": sel, "metric": "fm" if args.model == "flow" else "geo", "step": step, "path": path})
                    top.sort(key=lambda r: r["val_err"])
                    for r in top[args.keep_top:]:
                        if osp.exists(r["path"]):
                            os.remove(r["path"])
                    top = top[:args.keep_top]
                    json.dump(top, open(osp.join(args.out, "ckpt", "top.json"), "w"), indent=1)
            if args.snapshot_every and step % args.snapshot_every == 0 and main_proc:
                save_weights(osp.join(args.out, "ckpt", f"snap_{step:08d}.pt"), {"val": v})

        if step % args.sync_every == 0 or step == args.steps:
            if main_proc:
                if time.time() - last_ck > 60 * args.ckpt_minutes:
                    FLAGS["save"] = True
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
