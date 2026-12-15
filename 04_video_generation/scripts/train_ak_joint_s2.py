"""FrameFlow-Joint stage 2: short fine-tune from stage-1 EMA weights with two guarded extra losses.

  flow       main term (as stage 1): || z^ - z ||^2, angles drawn mostly around the motion scale (--motion_frac of the
             clips: log-normal around --motion_angle deg; the rest from the stage-1 logit-normal)
  pix        LPIPS + L1 of decoded z^ against the REAL frames, only on --pix_n clips per micro-batch whose angle is
             forced into [--pix_amin, --pix_amax] deg (well below the 5.6 deg first-step motion: the future is fixed
             there, so this sharpens detail without averaging futures); --pix_frames random frames per clip
  motion     batch-level: --mot_n clips per micro-batch are sampled with a --mot_steps-step sampler (no grad, except
             the last step); per-horizon step angles (frame k-1 -> k, k = 1..T) averaged over the batch are matched
             to the real data's per-horizon means (relative squared error). Never ties a sample to its own future.
  guards     each extra loss ramps 0 -> weight over --ramp_samples, and its gradient on the output head is capped
             at --grad_frac x the flow loss's gradient there.

No DDP wrapper (several forwards per backward): gradients are all-reduced by hand. GPU-count independent as stage 1
(fixed global batch, samples_seen, seeded global permutation, atomic latest.pt, SIGTERM-safe). Decoder frozen.
Eval every --eval_every samples on fixed val windows: single + best-of-4 LPIPS, motion ratio, seed spread, FD-DINO;
ckpt/s2_<samples>.pt each time; "ROLLBACK" flag if spread shrinks below --spread_tol x baseline or best-of-4 worsens.
"""
import argparse
import datetime
import json
import math
import os
import os.path as osp
import signal
import sys
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

VID = osp.dirname(osp.dirname(osp.abspath(__file__)))  # <repo>/04_video_generation: spherevideo/, halfsphere/, scripts/
REPO = osp.dirname(VID)  # repository root: sphere/, workspace/, _setup/ (repo-relative paths resolve here)
sys.path.insert(0, REPO)
sys.path.insert(0, VID)
sys.path.insert(0, osp.join(VID, "scripts"))
_argv = sys.argv
sys.argv = [sys.argv[0], "--out", "/tmp/unused"]
import train_ak_joint as tj  # noqa: E402  (data, sampler, helpers)
sys.argv = _argv
from spherevideo.frameflow_joint import FrameFlowJoint, rotate, sample_angle, sph, sphere_noise  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--out", required=True)
p.add_argument("--init", required=True, help="stage-1 latest.pt (its EMA weights initialise net and EMA)")
p.add_argument("--motion_stats", default="/fs/gamma-projects/audio/aryanvib/ak_runs/joint_wv17/motion_stats.json")
p.add_argument("--lr", type=float, default=2e-5)
p.add_argument("--warmup_samples", type=int, default=12800)
p.add_argument("--total_samples", type=int, default=512_000, help="8K steps at global batch 64")
p.add_argument("--global_batch", type=int, default=64)
p.add_argument("--batch_size", type=int, default=8)
p.add_argument("--ema", type=float, default=0.999)
p.add_argument("--clip", type=float, default=1.0)
p.add_argument("--motion_frac", type=float, default=0.7)
p.add_argument("--motion_angle", type=float, default=10.0)
p.add_argument("--motion_sigma", type=float, default=0.5)
p.add_argument("--w_pix", type=float, default=1.0)
p.add_argument("--pix_n", type=int, default=2)
p.add_argument("--pix_frames", type=int, default=4)
p.add_argument("--pix_amin", type=float, default=0.5)
p.add_argument("--pix_amax", type=float, default=3.0)
p.add_argument("--w_mot", type=float, default=1.0)
p.add_argument("--mot_n", type=int, default=4)
p.add_argument("--mot_steps", type=int, default=4)
p.add_argument("--ramp_samples", type=int, default=96_000, help="1.5K steps")
p.add_argument("--grad_frac", type=float, default=0.15)
p.add_argument("--grad_frac_mot", type=float, default=-1.0, help="cap for the motion loss (default = --grad_frac)")
p.add_argument("--eval_every", type=int, default=64_000, help="1K steps")
p.add_argument("--eval_windows", type=int, default=64)
p.add_argument("--guidance", type=float, default=1.5)
p.add_argument("--spread_tol", type=float, default=0.95)
p.add_argument("--best_tol", type=float, default=0.003)
p.add_argument("--ckpt_minutes", type=float, default=20.0)
p.add_argument("--workers", type=int, default=3)
p.add_argument("--seed", type=int, default=1)
p.add_argument("--stop_at", type=int, default=0)
args, _ = p.parse_known_args()
FLAGS = {"save": False, "stop": False}


def on_signal(sig, frame):
    FLAGS["save"] = FLAGS["stop"] = True


class S2Set(torch.utils.data.Dataset):
    """window -> (latents [T+1,N,D] f16, real frames uint8 [T+1,3,H,W])."""

    def __init__(self, wins):
        self.wins, self.lat = wins, tj.Lat()

    def __len__(self):
        return len(self.wins)

    def __getitem__(self, i):
        from ak_frames import load_window
        w = self.wins[i]
        return tj.window_latents(self.lat, w), load_window(w["video_id"], w["f0"], range(tj.args.T + 1), root=tj.args.frames_dir)


class DinoFeats:  # DINOv3 CLS of decoded frames (local weights), as the stage-1 FD
    def __init__(self, dev):
        from transformers import AutoModel
        self.m = AutoModel.from_pretrained("facebook/dinov3-vits16plus-pretrain-lvd1689m", local_files_only=True).to(dev).eval().requires_grad_(False)
        self.mu = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
        self.sd = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)

    @torch.no_grad()
    def __call__(self, x):
        x = F.interpolate((x + 1) / 2, size=224, mode="bicubic", align_corners=False).clamp(0, 1)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return self.m(pixel_values=(x - self.mu) / self.sd).last_hidden_state[:, 0].float().cpu()


def stage2_angles(B, dev):
    a1 = sample_angle(B, dev, tj.args.angle_shift, tj.args.angle_scale)
    a2 = torch.deg2rad(torch.exp(torch.randn(B, device=dev) * args.motion_sigma + math.log(args.motion_angle))).clamp(math.radians(0.3), math.pi / 2 - 1e-3)
    return torch.where(torch.rand(B, device=dev) < args.motion_frac, a2, a1)


def step_angles(z0, zs):
    """per-horizon step angle (deg) [B,T]: frame k-1 -> k, frame 0 = z0. Differentiable."""
    prev = torch.cat([z0[:, None], zs[:, :-1]], 1).flatten(2)
    cur = zs.flatten(2)
    c = (prev * cur).sum(-1) / (prev.norm(dim=-1) * cur.norm(dim=-1)).clamp_min(1e-8)
    return torch.rad2deg(torch.acos(c.clamp(-1 + 1e-6, 1 - 1e-6)))


def rollout_last_grad(net, z0, steps, rho):
    """short sampler (guidance 1) from 90 deg; no grad except the final prediction. -> frames [B,T,N,D] on the sphere."""
    B = z0.shape[0]
    shp = (B, net.T, *z0.shape[1:])
    s = torch.randn((B, 1, *z0.shape[1:]), device=z0.device)
    za = sph(rho * s + math.sqrt(1 - rho * rho) * torch.randn(shp, device=z0.device))
    grid = [(math.pi / 2) * (1 - i / steps) for i in range(steps + 1)]
    with torch.no_grad():
        for i in range(steps - 1):
            a, a2 = grid[i], grid[i + 1]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                zh = sph(net(z0, za, torch.full((B,), a, device=z0.device)))
            from spherevideo.frameflow_joint import orth
            eh = sph(orth(za - math.cos(a) * zh, zh))
            za = math.cos(a2) * zh + math.sin(a2) * eh
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return sph(net(z0, za.detach(), torch.full((B,), grid[steps - 1], device=z0.device)))


def frechet(a, b):
    from scipy import linalg
    mu1, mu2 = a.mean(0), b.mean(0)
    s1, s2 = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    cs, _ = linalg.sqrtm(s1 @ s2, disp=False)
    return float(((mu1 - mu2) ** 2).sum() + np.trace(s1 + s2 - 2 * cs.real))


@torch.no_grad()
def evaluate(net, wins, bb, lp, dino, rank, world, dev):
    was = net.training
    net.eval()
    T = tj.args.T
    dec = lambda z: torch.cat([bb.decode(z[i:i + 17], 0.0) for i in range(0, z.shape[0], 17)]).float().clamp(-1, 1)
    acc = torch.zeros(6, device=dev, dtype=torch.float64)  # single, best4, freeze, gen_step, real_step, n
    spread = torch.zeros(T, device=dev, dtype=torch.float64)
    fg, fr_ = [], []
    lat = tj.Lat()
    from ak_frames import load_window
    for i in range(rank, len(wins), world):
        w = wins[i]
        z = tj.window_latents(lat, w).to(dev).float()
        real = load_window(w["video_id"], w["f0"], range(T + 1), root=tj.args.frames_dir).to(dev).float() / 127.5 - 1
        ss = [net.sample(z[:1], steps=30, guidance=args.guidance, rho=tj.args.rho, generator=torch.Generator(device=dev).manual_seed(1_000_003 * s + i))[0]
              for s in range(4)]
        Ls = []
        for s, zs in enumerate(ss):
            x = dec(zs)
            Ls.append(float(lp.full(x, real[1:]).mean()))
            if s == 0:
                fg.append(dino(x))
                fr_.append(dino(real[1:]))
                acc[3] += float(tj.geo_deg(torch.cat([z[:1], zs[:-1]]), zs).mean())
        acc[0] += Ls[0]
        acc[1] += min(Ls)
        acc[2] += float(lp.full(dec(z[:1]).expand(T, -1, -1, -1), real[1:]).mean())
        acc[4] += float(tj.geo_deg(z[:-1], z[1:]).mean())
        acc[5] += 1
        spread += torch.stack([tj.geo_deg(ss[a], ss[b]) for a in range(4) for b in range(a + 1, 4)]).mean(0).double()
    loc = {"g": torch.cat(fg).numpy() if fg else np.zeros((0, 384), np.float32), "r": torch.cat(fr_).numpy() if fr_ else np.zeros((0, 384), np.float32)}
    if world > 1:
        dist.all_reduce(acc)
        dist.all_reduce(spread)
        allf = [None] * world
        dist.all_gather_object(allf, loc)
        loc = {k: np.concatenate([q[k] for q in allf]) for k in loc}
    n = max(float(acc[5]), 1.0)
    sk = (spread / n).tolist()
    net.train(was)
    return {"val_lpips": float(acc[0]) / n, "val_best4": float(acc[1]) / n, "val_freeze": float(acc[2]) / n,
            "val_motion_ratio": float(acc[3] / acc[4].clamp_min(1e-9)), "val_spread_k": [round(v, 3) for v in sk], "val_spread_mean": float(np.mean(sk)),
            "val_fd_dino": frechet(loc["g"], loc["r"]) if len(loc["g"]) > 400 else float("nan"), "windows": int(n)}


def main():
    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGUSR1, on_signal)
    world, rank, local = int(os.environ.get("WORLD_SIZE", 1)), int(os.environ.get("RANK", 0)), int(os.environ.get("LOCAL_RANK", 0))
    dev = torch.device("cuda", local)
    torch.cuda.set_device(dev)
    if world > 1:
        dist.init_process_group("nccl", device_id=dev, timeout=datetime.timedelta(minutes=60))
    main_proc = rank == 0
    os.makedirs(osp.join(args.out, "ckpt"), exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = True
    ini = torch.load(args.init, map_location="cpu", weights_only=False)
    for k, v in ini["args"].items():  # stage-1 data / model / flow settings
        setattr(tj.args, k, v)
    a1 = tj.args
    W = tj.load_windows()
    train = W["train"]
    ev_val = W["val"][::max(1, len(W["val"]) // args.eval_windows)][:args.eval_windows]
    accum = args.global_batch // (args.batch_size * world)
    assert accum * args.batch_size * world == args.global_batch
    net = FrameFlowJoint(T=a1.T, width=a1.width, depth=a1.depth, heads=a1.heads, grad_ckpt=True).to(dev)
    ema = FrameFlowJoint(T=a1.T, width=a1.width, depth=a1.depth, heads=a1.heads).to(dev).requires_grad_(False)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0, fused=True)
    lp_path = osp.join(args.out, "latest.pt")
    samples_seen, base, best4 = 0, None, None
    if osp.exists(lp_path):
        st = torch.load(lp_path, map_location="cpu", weights_only=False)
        net.load_state_dict(st["net"]); ema.load_state_dict(st["ema"]); opt.load_state_dict(st["opt"])
        samples_seen, base, best4 = st["samples_seen"], st.get("base"), st.get("best4")
        del st
    else:
        net.load_state_dict(ini["ema"]); ema.load_state_dict(ini["ema"])
    del ini
    real_step = torch.tensor(json.load(open(args.motion_stats))["step_k"], device=dev, dtype=torch.float32)[:a1.T]
    from halfsphere.backbone import SE2Backbone
    from halfsphere.metrics import HalfLPIPS
    bb = SE2Backbone.from_checkpoint(a1.dec_job, ckpt_fname=a1.dec_ckpt, dev_dir=a1.dec_dev_dir, device=dev, compute_dtype=torch.bfloat16)
    bb.g.encoder = None
    bb.g.decoder.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in torch.load(a1.dec_state, map_location="cpu", weights_only=False)["dec"].items()})
    bb.g.requires_grad_(False).eval()
    for m in bb.g.decoder.modules():
        if hasattr(m, "sdpa_mode"):
            m.sdpa_mode = "sdpa"
    lp = HalfLPIPS(dev)
    lp.fn.requires_grad_(False)
    dino = DinoFeats(dev)
    sampler = tj.GlobalBatchSampler(len(train), rank, world, args.batch_size, args.global_batch, args.seed, samples_seen)
    data = iter(torch.utils.data.DataLoader(S2Set(train), batch_sampler=sampler, num_workers=args.workers, pin_memory=True,
                                            persistent_workers=True, prefetch_factor=2, worker_init_fn=tj.worker_ignore_signals))
    torch.manual_seed(args.seed * 1000 + rank + samples_seen % 100_000)
    log_path = osp.join(args.out, "log.jsonl")
    head = net.out.weight
    params = [q for q in net.parameters()]

    def save():
        if main_proc:
            torch.save({"net": net.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(), "samples_seen": samples_seen, "base": base,
                        "best4": best4, "args": vars(args), "stage1_args": vars(a1), "model": "frameflow_joint_s2"}, lp_path + ".tmp")
            os.replace(lp_path + ".tmp", lp_path)
        if world > 1:
            dist.barrier()

    def run_eval():
        nonlocal base, best4
        te = time.time()
        r = evaluate(ema, ev_val, bb, lp, dino, rank, world, dev)
        r |= {"samples": samples_seen, "step": samples_seen // args.global_batch, "eval_s": round(time.time() - te)}
        if base is None:
            base = {"spread_mean": r["val_spread_mean"], "best4": r["val_best4"]}
        flags = []
        if r["val_spread_mean"] < args.spread_tol * base["spread_mean"]:
            flags.append("spread shrank")
        if best4 is not None and r["val_best4"] > best4 + args.best_tol:
            flags.append("best-of-4 worse")
        r["rollback"] = flags
        best4 = r["val_best4"] if best4 is None else min(best4, r["val_best4"])
        if main_proc:
            with open(log_path, "a") as fh:
                fh.write(json.dumps(r) + "\n")
            torch.save({"net": {k: v.half() for k, v in ema.state_dict().items()}, "args": vars(a1), "s2_args": vars(args), "eval": r,
                        "samples_seen": samples_seen, "model": "frameflow_joint"}, osp.join(args.out, "ckpt", f"s2_{samples_seen:07d}.pt"))
            print(f"{time.strftime('%F %T')} EVAL {samples_seen} samples (step {r['step']}): LPIPS {r['val_lpips']:.4f} best-of-4 {r['val_best4']:.4f} "
                  f"(freeze {r['val_freeze']:.4f}) motion {r['val_motion_ratio']:.3f} spread {r['val_spread_mean']:.2f} deg (k=16 {r['val_spread_k'][-1]:.2f}) "
                  f"FD-DINO {r['val_fd_dino']:.2f} | {'ROLLBACK: ' + ', '.join(flags) if flags else 'ok'} | {r['eval_s']} s", flush=True)

    if samples_seen == 0:
        run_eval()
    last_ck, tlog = time.time(), time.time()
    accl = np.zeros(6)
    nacc = 0
    flag = torch.zeros(1, device=dev)
    while samples_seen < args.total_samples:
        lr = args.lr * min(1.0, (samples_seen + 1) / args.warmup_samples)
        for g in opt.param_groups:
            g["lr"] = lr
        ramp = min(1.0, samples_seen / max(1, args.ramp_samples))
        for m in range(accum):
            z, fr = next(data)
            z = z.to(dev, non_blocking=True).float()
            z0, zc = z[:, 0], z[:, 1:]
            B = z.shape[0]
            a = stage2_angles(B, dev)
            P = min(args.pix_n, B)
            a[:P] = torch.deg2rad(torch.empty(P, device=dev).uniform_(args.pix_amin, args.pix_amax))
            za = rotate(zc, sphere_noise(zc, a1.rho), a)
            drop = torch.rand(B, device=dev) < a1.cond_drop
            drop[:P] = False
            with torch.autocast("cuda", dtype=torch.bfloat16):
                zh = net(z0, za, a, drop)
            l_flow = (zh.float() - zc).square().mean()
            # perceptual, tiny angles only
            fi = torch.randint(0, a1.T, (P, args.pix_frames), device=dev)
            zp = sph(zh[:P].float())[torch.arange(P, device=dev)[:, None], fi].reshape(-1, *zc.shape[2:])
            xr = (fr[:P, 1:].to(dev).float() / 127.5 - 1)[torch.arange(P, device=dev)[:, None], fi].reshape(-1, *fr.shape[2:])
            x = bb.decode(zp, 0.0).float().clamp(-1, 1)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                l_pix = lp.fn(x.contiguous(memory_format=torch.channels_last), xr.contiguous(memory_format=torch.channels_last)).view(-1).float().mean()
            l_pix = l_pix + (x - xr).abs().mean()
            # batch-level motion statistics from short rollouts
            zs = rollout_last_grad(net, z0[:args.mot_n], args.mot_steps, a1.rho).float()
            sa = step_angles(z0[:args.mot_n].float(), zs).mean(0)  # [T] batch mean per horizon
            l_mot = (((sa - real_step) / real_step) ** 2).mean()
            # gradient guards on the output head
            g_f = torch.autograd.grad(l_flow, head, retain_graph=True)[0].norm()
            g_p = torch.autograd.grad(l_pix, head, retain_graph=True)[0].norm()
            g_m = torch.autograd.grad(l_mot, head, retain_graph=True)[0].norm()
            wp = args.w_pix * ramp * min(1.0, float(args.grad_frac * g_f / (args.w_pix * g_p + 1e-12)))
            gfm = args.grad_frac if args.grad_frac_mot < 0 else args.grad_frac_mot
            wm = args.w_mot * ramp * min(1.0, float(gfm * g_f / (args.w_mot * g_m + 1e-12)))
            tot = l_flow + wp * l_pix + wm * l_mot
            (tot / accum).backward()
            accl += [float(l_flow), float(l_pix), float(l_mot), wp, wm, float(sa.mean() / real_step.mean())]
            nacc += 1
        if world > 1:
            for q in params:
                if q.grad is not None:
                    dist.all_reduce(q.grad)
                    q.grad /= world
        gn = torch.nn.utils.clip_grad_norm_(params, args.clip)
        opt.step()
        opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            torch._foreach_lerp_(list(ema.parameters()), params, 1 - args.ema)
        prev = samples_seen
        samples_seen += args.global_batch
        step = samples_seen // args.global_batch
        if main_proc and step % 20 == 0:
            m_ = accl / max(nacc, 1)
            print(f"{time.strftime('%F %T')} step {step} ({samples_seen} samples) flow {m_[0]:.5f} pix {m_[1]:.4f} mot {m_[2]:.4f} | w_pix {m_[3]:.3f} w_mot {m_[4]:.3f} "
                  f"(ramp {ramp:.2f}) rollout motion {m_[5]:.3f}x real | gn {float(gn):.3f} lr {lr:.1e} | {(time.time() - tlog) / 20:.2f} s/step", flush=True)
            with open(log_path, "a") as fh:
                fh.write(json.dumps({"samples": samples_seen, "step": step, "flow": m_[0], "pix": m_[1], "mot": m_[2], "w_pix": m_[3], "w_mot": m_[4],
                                     "rollout_motion": m_[5]}) + "\n")
            accl[:] = 0
            nacc = 0
            tlog = time.time()
        if samples_seen // args.eval_every > prev // args.eval_every or samples_seen >= args.total_samples:
            run_eval()
            save()
            last_ck = time.time()
        flag.zero_()
        if FLAGS["save"] or FLAGS["stop"] or time.time() - last_ck > 60 * args.ckpt_minutes or os.path.exists(osp.join(args.out, "STOP")) or \
                (args.stop_at and time.time() > args.stop_at - 480):
            flag[0] = 1 + float(FLAGS["stop"] or os.path.exists(osp.join(args.out, "STOP")) or (args.stop_at and time.time() > args.stop_at - 480))
        if world > 1:
            dist.all_reduce(flag, op=dist.ReduceOp.MAX)
        if flag[0] > 0:
            save()
            last_ck = time.time()
            FLAGS["save"] = False
            if flag[0] > 1:
                break
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
