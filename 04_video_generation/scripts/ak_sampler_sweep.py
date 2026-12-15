"""Inference-only sampler sweep for the FrameFlow-ST (x-prediction) checkpoint on the VALIDATION split (never test).

Question: can sampling settings alone make FrameFlow's samples diverse (and better)? The full-val rehearsal
(_setup/ucf/paper/review/ak_final/val_rehearsal_fn4000_ff6000) found 8 samples per window nearly identical.

Sampler = train_ak.sample_clip (imported, never edited): x0 = sigma * rho-correlated tangent noise (per-row generator),
FrameFlow.sample(..., steps, guidance, x0, temp) with the XPred wrapper ((1 - tau) clamp from the checkpoint).
  temp     : FrameFlow._flow multiplies x0 by temp, so (sigma, temp) act only through sigma * temp (same seeds).
  guidance : FrameFlow._flow CFG, v = v_u + g (v_c - v_u), v_u = net with drop=True (the learned null_z condition the
             model was trained with at cond_drop 0.1); XPred is linear in y^, so this is CFG on the x-prediction too.
Grid: sigma {0.5,1.0,1.5} x temp {1.0,1.3} x guidance {1,2} at 25 Euler steps (12 configs), then the best 2 (best-of-4
latent error among configs with LPIPS <= baseline + 0.005) again at 50 steps.

Windows: val windows exactly as train_ak / eval_ak_test select them (chunk 0, clean, sorted by video_id), evenly strided
subset of --windows (train_ak --val_max rule). Samples j = 0..S-1 seeded as eval_ak_test.ff_seed (j = 0 = the trainer's
val seed), identical for every config. Metrics reuse eval_ak_test helpers (lat_metrics, pix_metrics, Boot, fd_block)
and train_ak (DinoFeats, frechet, decoder call). References on the same windows: freeze, decoded truth, FrameNet.

Resumable: per-config raw arrays in <out>/cache/<name>.npz (skipped if present).

  python 04_video_generation/scripts/ak_sampler_sweep.py                  # full sweep
  python 04_video_generation/scripts/ak_sampler_sweep.py --bench 1        # timing / memory only
"""
import argparse
import json
import os
import os.path as osp
import subprocess
import sys
import time

import numpy as np
import torch

VID = osp.dirname(osp.dirname(osp.abspath(__file__)))  # <repo>/04_video_generation: spherevideo/, halfsphere/, scripts/
REPO = osp.dirname(VID)  # repository root: sphere/, workspace/, _setup/ (repo-relative paths resolve here)
sys.path.insert(0, REPO)
sys.path.insert(0, VID)
sys.path.insert(0, osp.join(VID, "scripts"))
_argv = sys.argv
sys.argv = [_argv[0], "--fn_run", "/nonexistent", "--ff_run", "/nonexistent", "--split", "val"]
import eval_ak_test as EA  # noqa: E402  (read-only reuse; imports train_ak as EA.TA)
sys.argv = _argv
TA = EA.TA

EVC = "/fs/gamma-projects/audio/aryanvib/ak_runs/_evalcopy"
p = argparse.ArgumentParser()
p.add_argument("--ff_ckpt", default=f"{EVC}/frameflow_step6000.pt")
p.add_argument("--fn_ckpt", default=f"{EVC}/framenet_step4000.pt")
p.add_argument("--out", default=osp.join(REPO, "_setup/ucf/paper/review/ak_sampler_sweep"))
p.add_argument("--windows", type=int, default=48)
p.add_argument("--samples", type=int, default=4)
p.add_argument("--gen_rows", type=int, default=8, help="rows (window x sample) per sampling call")
p.add_argument("--sigmas", type=float, nargs="+", default=[0.5, 1.0, 1.5])
p.add_argument("--temps", type=float, nargs="+", default=[1.0, 1.3])
p.add_argument("--guidances", type=float, nargs="+", default=[1.0, 2.0])
p.add_argument("--steps_long", type=int, default=50)
p.add_argument("--n_long", type=int, default=2)
p.add_argument("--lpips_tol", type=float, default=0.005)
p.add_argument("--fd_boot", type=int, default=100)
p.add_argument("--strip_windows", type=int, default=5)
p.add_argument("--mem_frac", type=float, default=13.5 / 24.0, help="hard cap on this process's GPU memory (fraction of the card)")
p.add_argument("--bench", type=int, default=0)
p.add_argument("--max_configs", type=int, default=0, help="stop after this many new configs (0 = all)")
p.add_argument("--extra_sigmas", type=float, nargs="*", default=[], help="SUPPLEMENTARY configs (temp 1, guidance 1, 25 steps) run "
               "after the grid + 50-step reruns; never eligible for the 50-step pick or the main best pick")
p.add_argument("--extra_guidances", type=float, nargs="*", default=[], help="SUPPLEMENTARY configs (baseline sigma, temp 1, 25 steps)")
p.add_argument("--scheds", nargs="*", default=[], help="NON-UNIFORM time schedules (guidance 1, temp 1), each 'name:sigma:N', name in "
               "pow2 pow3 (tau_i = (i/N)^p), shift3 shift6 (inverted SD3 shift tau_i = t_i / (s - (s-1) t_i), dense near tau 0), "
               "unif (same uniform grid as the official sampler, through the custom loop). Run in the given order after the grid")
p.add_argument("--strip_configs", nargs="*", default=[], help="also write strip videos for these config names")
p.add_argument("--deadline", type=float, default=0, help="unix time: do not START a config expected to end after deadline - 300 s")
args = p.parse_args()
T, S = 32, args.samples
EA.args.n_boot, EA.args.n_boot_k = 10000, 2000


def log(m):
    print(f"{time.strftime('%T')} {m}", flush=True)


def cname(c):
    sch = c.get("sched", "uniform")
    return f"s{c['sigma']:g}_t{c['temp']:g}_g{c['guidance']:g}_n{c['steps']}" + ("" if sch == "uniform" else f"_{sch}")


def schedule(name, N):
    """tau_0 = 0 < ... < tau_N = 1 (python floats)."""
    t = [i / N for i in range(N + 1)]
    if name == "unif":
        return [i * (1.0 / N) for i in range(N)] + [1.0]
    if name.startswith("pow"):
        q = float(name[3:])
        return [x ** q for x in t]
    if name.startswith("shift"):
        s_ = float(name[5:])
        return [x / (s_ - (s_ - 1) * x) for x in t]
    raise ValueError(name)


@torch.no_grad()
def main():
    t_start = time.time()
    os.chdir(REPO)
    dev = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(args.mem_frac, 0)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = False
    out = args.out
    os.makedirs(osp.join(out, "cache"), exist_ok=True)

    ff, aa, ff_info = EA.load_model(args.ff_ckpt, "flow", dev)
    fn, fa, fn_info = EA.load_model(args.fn_ckpt, "framenet", dev)
    for k in ("latent_dir", "manifest", "frames_dir", "videos_dir", "split_col", "drop_jump", "cuts_manifest", "dec_job", "dec_ckpt", "dec_dev_dir", "val_bs"):
        setattr(TA.args, k, aa.get(k, getattr(TA.args, k)))
    TA.args.temp_split, TA.args.val_max, TA.args.T, TA.args.workers = 0, 0, T, 2
    rows, man = EA.split_rows("val", TA.args)
    _, ta_val, _ = TA.load_windows()
    assert [(r["video_id"], r["chunk_idx"]) for r in rows] == [(r["video_id"], r["chunk_idx"]) for r in ta_val]
    n_all = len(rows)
    rows = rows[::max(1, len(rows) // args.windows)][:args.windows]
    W = len(rows)
    vids = [r["video_id"] for r in rows]
    log(f"val {n_all} windows -> {W} (stride {max(1, n_all // args.windows)}); FrameFlow step {ff_info['step']} sampling {ff_info['sampling']}")

    # all windows in memory (latents fp16 + real frames uint8)
    dl = TA.loader(TA.AKWindows(rows, "val", T), TA.ListSampler(list(range(W))), 4, 2)
    Z, R = torch.zeros(W, T + 1, 256, 384, dtype=torch.float16), torch.zeros(W, T + 1, 3, 256, 256, dtype=torch.uint8)
    for z, fr, ii in dl:
        Z[ii], R[ii] = z.half(), fr
    log(f"loaded {W} windows ({time.time() - t_start:.0f} s)")

    from halfsphere.backbone import SE2Backbone
    from halfsphere.metrics import HalfLPIPS
    bb = SE2Backbone.from_checkpoint(aa["dec_job"], ckpt_fname=aa["dec_ckpt"], dev_dir=aa["dec_dev_dir"], device=dev,
                                     compute_dtype=torch.bfloat16 if aa.get("pix_bf16", 1) else torch.float32)
    bb.g.requires_grad_(False)
    bb.g.encoder = None
    lp = HalfLPIPS(dev)
    lp.fn.requires_grad_(False)
    dino = TA.DinoFeats(dev)
    dec = lambda z: torch.cat([bb.decode(z[i:i + 33], 0.0) for i in range(0, z.shape[0], 33)]).float().clamp(-1, 1)

    def sample_sched(cfg, z0, seeds):
        """= train_ak.sample_clip + FrameFlow.sample/_flow (x-pred, v = (y^ - x) / (1 - tau) clamped, Euler, tangent
        re-projection, CFG with null_z) but on the tau grid schedule(cfg['sched'], cfg['steps'])."""
        taus = schedule(cfg["sched"], cfg["steps"])
        gens = [torch.Generator(device=z0.device).manual_seed(int(s)) for s in seeds]
        z0 = z0.float()
        B = z0.shape[0]
        x = cfg["sigma"] * ff.noise(z0, T, gens) * cfg["temp"]
        sig = torch.zeros(B, device=dev)
        no = torch.zeros(B, dtype=torch.bool, device=dev)
        clamp = aa["clamp"]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for i in range(len(taus) - 1):
                tau = torch.full((B,), taus[i], device=dev)
                den = (1 - tau.view(-1, 1, 1, 1).float()).clamp_min(clamp)
                v = (ff.net(x, tau, z0, sig, no).float() - x.float()) / den
                if cfg["guidance"] != 1.0:
                    vu = (ff.net(x, tau, z0, sig, ~no).float() - x.float()) / den
                    v = vu + cfg["guidance"] * (v - vu)
                x = ff._tan(z0, x + v * (taus[i + 1] - taus[i]))
            y = x * ff.s_k[:T].view(1, T, 1, 1)
            with torch.autocast("cuda", enabled=False):
                zz = z0[:, None].expand_as(y).reshape(B * T, *z0.shape[1:])
                return TA.exp_map(zz, y.reshape(B * T, *z0.shape[1:]).float()).view_as(y).float()

    def gen(cfg, z0, seeds):
        if cfg.get("sched", "uniform") != "uniform":
            return torch.cat([sample_sched(cfg, z0[i:i + args.gen_rows], seeds[i:i + args.gen_rows])
                              for i in range(0, z0.shape[0], args.gen_rows)])
        a = aa | {"sigma": cfg["sigma"], "val_temp": cfg["temp"], "val_guidance": cfg["guidance"], "val_steps": cfg["steps"]}
        with EA.Role(a):
            return torch.cat([TA.sample_clip(ff, z0[i:i + args.gen_rows], seeds[i:i + args.gen_rows], T)
                              for i in range(0, z0.shape[0], args.gen_rows)])

    wpb = max(1, args.gen_rows // S)  # windows per generation batch

    if args.scheds:  # the custom loop on the uniform grid must reproduce the official sampler
        z0c = Z[:wpb, 0].to(dev).float().repeat_interleave(S, 0)
        sc = [EA.ff_seed(v, j) for v in vids[:wpb] for j in range(S)]
        c0 = {"sigma": aa["sigma"], "temp": 1.0, "guidance": 1.0, "steps": aa["val_steps"]}
        za, zb = gen(c0, z0c, sc), gen(c0 | {"sched": "unif"}, z0c, sc)
        dmax = float(EA.geo(za, zb).max())
        log(f"custom-loop check (uniform grid, {z0c.shape[0]} rows): max geodesic diff vs train_ak.sample_clip {dmax:.4f} deg")
        assert dmax < 0.05, dmax

    if args.bench:
        z0 = Z[:wpb, 0].to(dev).float().repeat_interleave(S, 0)
        seeds = [EA.ff_seed(v, j) for v in vids[:wpb] for j in range(S)]
        for g in (1.0, 2.0):
            cfg = {"sigma": 0.5, "temp": 1.0, "guidance": g, "steps": 25}
            gen(cfg, z0, seeds)
            torch.cuda.synchronize()
            t0 = time.time()
            gen(cfg, z0, seeds)
            torch.cuda.synchronize()
            log(f"bench guidance {g}: {z0.shape[0]} rows x 25 steps in {time.time() - t0:.1f} s; peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")
        t0 = time.time()
        x = dec(torch.cat([z0[:1], Z[0, 1:].to(dev).float()]))
        EA.pix_metrics(x, R[0].to(dev).float() / 127.5 - 1, lp)
        dino(x[1:])
        torch.cuda.synchronize()
        log(f"decode+metrics one clip {time.time() - t0:.2f} s; peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")
        os._exit(0)

    # ------------------------------------------------------------------ references (once): real, truth, freeze, FrameNet
    ref_path = osp.join(out, "cache", "_refs.npz")
    if not osp.exists(ref_path):
        t0 = time.time()
        Rf = {k: [] for k in ("real_pix_move", "real_pix_flicker", "real_lat_move", "real_dino")}
        Pm = {m: {k: [] for k in ("lpips", "psnr", "ssim", "move", "flicker")} for m in ("truth", "freeze", "framenet")}
        Lm = {m: {k: [] for k in ("err", "move", "flicker")} for m in ("freeze", "framenet")}
        Dm = {m: [] for m in ("truth", "freeze", "framenet")}
        for w in range(W):
            z = Z[w].to(dev).float()
            z0, zk = z[0], z[1:]
            xr = R[w].to(dev).float() / 127.5 - 1
            with EA.Role(fa):
                zfn = TA.sample_clip(fn, z0[None], [0], T)[0]
            rm = EA.lat_metrics(zk, z0, zk)
            mf = EA.lat_metrics(zfn, z0, zk)
            Rf["real_lat_move"].append(rm["move"].cpu().numpy())
            Lm["freeze"]["err"].append(rm["move"].cpu().numpy())
            Lm["freeze"]["move"].append(np.zeros(T))
            Lm["freeze"]["flicker"].append(np.zeros(T))
            for k in ("err", "move", "flicker"):
                Lm["framenet"][k].append(mf[k].cpu().numpy())
            xt, xfn = dec(z), dec(torch.cat([z0[None], zfn]))
            xfz = xfn[:1].expand(T + 1, -1, -1, -1)
            Rf["real_pix_move"].append(((xr[1:] - xr[:1]).abs().mean(dim=(1, 2, 3)) / 2).cpu().numpy())
            Rf["real_pix_flicker"].append(float((xr[1:] - xr[:-1]).abs().mean() / 2))
            Rf["real_dino"].append(dino(xr[1:]).numpy())
            for m, x in (("truth", xt), ("freeze", xfz), ("framenet", xfn)):
                for k, v in EA.pix_metrics(x, xr, lp).items():
                    Pm[m][k].append(v.cpu().numpy())
            Dm["truth"].append(dino(xt[1:]).numpy())
            Dm["freeze"].append(dino(xfz[:1]).expand(T, -1).numpy())
            Dm["framenet"].append(dino(xfn[1:]).numpy())
        A = lambda L: np.stack(L).astype(np.float32)
        np.savez(ref_path, **{k: A(v) for k, v in Rf.items()}, **{f"pix_{m}_{k}": A(v) for m in Pm for k, v in Pm[m].items()},
                 **{f"lat_{m}_{k}": A(v) for m in Lm for k, v in Lm[m].items()}, **{f"dino_{m}": A(v).astype(np.float16) for m, v in Dm.items()})
        log(f"references done in {time.time() - t0:.0f} s; peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")
    ref = dict(np.load(ref_path))

    # ------------------------------------------------------------------ one config -> raw arrays
    seeds_all = [EA.ff_seed(v, j) for v in vids for j in range(S)]
    pairs = [(i, j) for i in range(S) for j in range(i + 1, S)]

    def run_config(cfg):
        path = osp.join(out, "cache", cname(cfg) + ".npz")
        if osp.exists(path):
            return dict(np.load(path)), False
        t0 = time.time()
        Lc = {k: [] for k in ("err", "move", "flicker", "spread", "xnorm", "ynorm")}
        Pc = {k: [] for k in ("lpips", "psnr", "ssim", "move", "flicker")}
        Dc = []
        tg = 0.0
        for w0 in range(0, W, wpb):
            ws = list(range(w0, min(W, w0 + wpb)))
            z = Z[ws].to(dev).float()
            z0, zk = z[:, 0], z[:, 1:]
            tt = time.time()
            zff = gen(cfg, z0.repeat_interleave(S, 0), seeds_all[w0 * S:(ws[-1] + 1) * S]).view(len(ws), S, T, *z0.shape[1:])
            torch.cuda.synchronize()
            tg += time.time() - tt
            for b, w in enumerate(ws):
                m = EA.lat_metrics(zff[b], z0[b], zk[b])
                for k in ("err", "move", "flicker"):
                    Lc[k].append(m[k].cpu().numpy())
                Lc["spread"].append(torch.stack([EA.geo(zff[b, i], zff[b, j]) for i, j in pairs]).mean(0).cpu().numpy())
                # final-sample norm ||y^|| / ||y|| in the model's unit-scale tangent (as scripts/review/ak_flow_diag.py)
                Lc["xnorm"].append(ff.target(z0[b:b + 1].expand(S, -1, -1), zff[b]).flatten(1).norm(dim=1).cpu().numpy())
                Lc["ynorm"].append(float(ff.target(z0[b:b + 1], zk[b:b + 1]).flatten(1).norm(dim=1)[0]))
                xr = R[w].to(dev).float() / 127.5 - 1
                pms, dn = [], []
                for j in range(S):
                    x = dec(torch.cat([z0[b:b + 1], zff[b, j]]))
                    pms.append(EA.pix_metrics(x, xr, lp))
                    dn.append(dino(x[1:]).numpy())
                for k in Pc:
                    Pc[k].append(np.stack([q[k].cpu().numpy() for q in pms]))
                Dc.append(np.stack(dn))
            del zff
        A = lambda L: np.stack(L).astype(np.float32)
        d = {f"lat_{k}": A(v) for k, v in Lc.items()} | {f"pix_{k}": A(v) for k, v in Pc.items()}
        d["dino"] = A(Dc).astype(np.float16)
        d["gen_s"] = np.float32(tg)
        d["total_s"] = np.float32(time.time() - t0)
        np.savez(path + ".tmp.npz", **d)
        os.replace(path + ".tmp.npz", path)
        log(f"{cname(cfg)}: gen {tg:.0f} s, total {time.time() - t0:.0f} s; peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")
        return dict(np.load(path)), True

    # ------------------------------------------------------------------ summaries
    bt = EA.Boot(W, 12345)
    rmo = ref["real_lat_move"].astype(np.float64)  # [W,T]
    rpm = ref["real_pix_move"].astype(np.float64)
    Fr = ref["real_dino"].astype(np.float32)
    fdr = np.random.default_rng(12345)
    fidx = [fdr.integers(0, W, W) for _ in range(args.fd_boot)] if args.fd_boot else None

    def ratio_k_range(num, den):
        r = num.sum(0) / np.maximum(den.sum(0), 1e-12)
        return [float(r.min()), float(r.max())]

    def summarize(d):
        E = d["lat_err"].astype(np.float64)  # [W,S,T]
        Ew = E.mean(2)  # [W,S]
        bo = Ew.min(1)
        single = Ew.mean(1)
        mv = d["lat_move"].astype(np.float64).mean(1)  # [W,T] mean over samples
        lw = d["pix_lpips"].astype(np.float64).mean(2)  # [W,S]
        pm = d["pix_move"].astype(np.float64).mean(1)  # [W,T]
        s = {"err_bo": bt.mean(bo), "err_single": bt.mean(single), "err_s0": bt.mean(Ew[:, 0]),
             "gap_single_minus_bo": bt.mean(single - bo), "spread": bt.mean(d["lat_spread"].astype(np.float64).mean(1)),
             "lat_move_ratio": bt.ratio(mv.sum(1), rmo.sum(1)), "lat_move_ratio_k_range": ratio_k_range(mv, rmo),
             "lat_flicker": bt.mean(d["lat_flicker"].astype(np.float64).mean((1, 2))),
             "lpips": bt.mean(lw.mean(1)), "lpips_bo": bt.mean(lw.min(1)), "lpips_s0": bt.mean(lw[:, 0]),
             "lpips_at_latent_best": bt.mean(lw[np.arange(W), Ew.argmin(1)]),
             "psnr": bt.mean(d["pix_psnr"].astype(np.float64).mean((1, 2))), "ssim": bt.mean(d["pix_ssim"].astype(np.float64).mean((1, 2))),
             "pix_move_ratio": bt.ratio(pm.sum(1), rpm.sum(1)), "pix_flicker": bt.mean(d["pix_flicker"].astype(np.float64).mean(1)),
             "err_per_sample": EA.r4(Ew.mean(0)), "lpips_per_sample": EA.r4(lw.mean(0)),
             "spread_k": EA.r4(d["lat_spread"].astype(np.float64).mean(0)[::4]),
             "lat_move_ratio_k": EA.r4((mv.sum(0) / rmo.sum(0))[::4])}
        Fg = d["dino"].astype(np.float32)
        fd0 = EA.fd_block(Fg[:, 0], Fr, fidx)
        s["fd_dino_s0"], s["fd_dino_s0_ci"], s["fd_dyn_s0"] = fd0["fd_dino"], fd0.get("fd_dino_boot_ci"), fd0["fd_dyn"]
        s["fd_dino_mean_over_samples"] = float(np.mean([TA.frechet(Fg[:, j].reshape(-1, 384), Fr.reshape(-1, 384)) for j in range(S)]))
        s["timing_s"] = {"gen": float(d["gen_s"]), "total": float(d["total_s"])}
        if "lat_xnorm" in d:  # mean_w mean_s ||y^|| / mean_w ||y||
            s["norm_ratio"] = bt.ratio(d["lat_xnorm"].astype(np.float64).mean(1), d["lat_ynorm"].astype(np.float64))
        pw = {"err_bo": bo, "err_single": single, "lpips": lw.mean(1), "spread": d["lat_spread"].astype(np.float64).mean(1),
              "gap": single - bo}
        return s, pw

    # references
    refsum = {}
    for m in ("truth", "freeze", "framenet"):
        lpw = ref[f"pix_{m}_lpips"].astype(np.float64).mean(1)
        r = {"lpips": bt.mean(lpw), "psnr": bt.mean(ref[f"pix_{m}_psnr"].astype(np.float64).mean(1)),
             "pix_move_ratio": bt.ratio(ref[f"pix_{m}_move"].astype(np.float64).sum(1), rpm.sum(1)),
             "pix_flicker": bt.mean(ref[f"pix_{m}_flicker"].astype(np.float64))}
        r.update({k: v for k, v in EA.fd_block(ref[f"dino_{m}"].astype(np.float32), Fr, fidx).items()})
        if m in ("freeze", "framenet"):
            e = ref[f"lat_{m}_err"].astype(np.float64)
            mv = ref[f"lat_{m}_move"].astype(np.float64)
            r |= {"err": bt.mean(e.mean(1)), "lat_move_ratio": bt.ratio(mv.sum(1), rmo.sum(1)),
                  "lat_flicker": bt.mean(ref[f"lat_{m}_flicker"].astype(np.float64).mean(1))}
            r["_pw_err"] = e.mean(1)
        r["_pw_lpips"] = lpw
        refsum[m] = r
    refsum["real"] = {"pix_flicker": bt.mean(ref["real_pix_flicker"].astype(np.float64)),
                      "lat_move_deg": bt.mean(rmo.mean(1)), "lat_move_k": EA.r4(rmo.mean(0)[::4]),
                      "fd_dino_real_halves": TA.frechet(Fr[0::2].reshape(-1, 384), Fr[1::2].reshape(-1, 384))}

    # ------------------------------------------------------------------ sweep
    base_cfg = {"sigma": aa["sigma"], "temp": aa["val_temp"], "guidance": aa["val_guidance"], "steps": aa["val_steps"]}
    grid = [{"sigma": s_, "temp": t_, "guidance": g_, "steps": 25} for g_ in args.guidances for s_ in args.sigmas for t_ in args.temps]
    grid.sort(key=lambda c: c != base_cfg)  # baseline first
    assert grid[0] == base_cfg, (grid[0], base_cfg)
    res, PW, n_new = {}, {}, 0

    def do(cfg):
        nonlocal n_new
        cached = osp.exists(osp.join(out, "cache", cname(cfg) + ".npz"))
        if args.max_configs and n_new >= args.max_configs and not cached:
            return False
        est = 17.0 * cfg["steps"] * (2 if cfg["guidance"] != 1.0 else 1) * W * S / 192 + 45  # A5000 measured: 424 s gen at 25 steps
        if args.deadline and not cached and time.time() + est > args.deadline - 300:
            log(f"{cname(cfg)}: skipped (would end after the deadline; est {est:.0f} s)")
            return None
        d, new = run_config(cfg)
        n_new += new
        s, pw = summarize(d)
        res[cname(cfg)] = {"config": cfg | {"noise_scale": cfg["sigma"] * cfg["temp"]}} | s
        PW[cname(cfg)] = pw
        return True

    for cfg in grid:
        if not do(cfg):
            log("max_configs reached: stopping (rerun to continue)")
            os._exit(0)
    bname = cname(base_cfg)
    base_lp = res[bname]["lpips"]["mean"]
    ok = [k for k in res if res[k]["lpips"]["mean"] <= base_lp + args.lpips_tol]
    rank25 = sorted(ok, key=lambda k: res[k]["err_bo"]["mean"]) + sorted([k for k in res if k not in ok], key=lambda k: res[k]["err_bo"]["mean"])
    long_from = rank25[:args.n_long]
    for k in long_from:
        if not do({kk: v for kk, v in res[k]["config"].items() if kk not in ("noise_scale", "supplementary")} | {"steps": args.steps_long}):
            log("max_configs reached: stopping (rerun to continue)")
            os._exit(0)
    extra = [{"sigma": s_, "temp": 1.0, "guidance": 1.0} for s_ in args.extra_sigmas] + \
            [{"sigma": base_cfg["sigma"], "temp": 1.0, "guidance": g_} for g_ in args.extra_guidances]
    for e_ in extra:  # supplementary: finer noise scales / guidance, never in the 50-step pick or the main best pick
        if do(e_ | {"steps": 25, "supplementary": True}) is False:
            log("max_configs reached: stopping (rerun to continue)")
            os._exit(0)
    for spec in args.scheds:  # non-uniform time schedules (eligible for the best pick)
        nm, sg, N = spec.split(":")
        if do({"sigma": float(sg), "temp": 1.0, "guidance": 1.0, "steps": int(N), "sched": nm}) is False:
            log("max_configs reached: stopping (rerun to continue)")
            os._exit(0)

    # paired differences vs baseline and vs FrameNet
    for k in res:
        if k == bname:
            continue
        a_, b_ = PW[k], PW[bname]
        res[k]["paired_vs_baseline"] = {m: bt.paired(a_[m], b_[m]) for m in ("err_bo", "err_single", "lpips", "spread", "gap")}
    for k in res:
        res[k]["paired_vs_framenet"] = {"err_bo - framenet_err": bt.paired(PW[k]["err_bo"], refsum["framenet"]["_pw_err"]),
                                        "lpips - framenet_lpips": bt.paired(PW[k]["lpips"], refsum["framenet"]["_pw_lpips"])}
        res[k]["paired_vs_freeze"] = {"err_bo - freeze_err": bt.paired(PW[k]["err_bo"], refsum["freeze"]["_pw_err"])}
    main_ = [k for k in res if not res[k]["config"].get("supplementary")]
    ok = [k for k in main_ if res[k]["lpips"]["mean"] <= base_lp + args.lpips_tol]
    best = min(ok, key=lambda k: res[k]["err_bo"]["mean"])
    best_any = min(main_, key=lambda k: res[k]["err_bo"]["mean"])
    ok_all = [k for k in res if res[k]["lpips"]["mean"] <= base_lp + args.lpips_tol]
    best_incl_supp = min(ok_all, key=lambda k: res[k]["err_bo"]["mean"])
    for r in refsum.values():
        for k in [k for k in r if k.startswith("_pw")]:
            r.pop(k)

    # ------------------------------------------------------------------ strip videos (baseline + best): real row + samples 0..3
    sw = list(np.linspace(0, W - 1, args.strip_windows).round().astype(int))
    videos = {}

    def write_strip(rows_u8, path):  # list of [33,3,H,1280] uint8 rows -> stacked mp4 (as ak_progress_render.write_strip)
        strip = torch.cat(rows_u8, dim=2).permute(0, 2, 3, 1).contiguous().numpy()
        tmp = f"{path}.{os.getpid()}.tmp.mp4"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{strip.shape[2]}x{strip.shape[1]}",
                        "-framerate", "8", "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", "18", "-pix_fmt", "yuv420p",
                        "-movflags", "+faststart", "-r", "8", tmp], input=strip.tobytes(), check=True)
        os.replace(tmp, path)

    to_u8 = lambda x: ((x + 1) * 127.5).round().clamp(0, 255).to(torch.uint8).cpu()
    os.makedirs(osp.join(out, "videos"), exist_ok=True)
    sched_ = [k for k in res if res[k]["config"].get("sched") not in (None, "unif")]
    best_sched = min(sched_, key=lambda k: res[k]["err_bo"]["mean"]) if sched_ else None
    strips = [("baseline", bname), ("best", best)] + ([("best_sched", best_sched)] if best_sched and best_sched != best else []) + \
             [("extra", k) for k in args.strip_configs if k in res]
    for tag, k in strips:
        cfg = {kk: v for kk, v in res[k]["config"].items() if kk not in ("noise_scale", "supplementary")}
        path = osp.join(out, "videos", f"strip_{tag}_{k}.mp4")
        z = Z[sw].to(dev).float()
        z0 = z[:, 0]
        zff = gen(cfg, z0.repeat_interleave(S, 0), [EA.ff_seed(vids[w], j) for w in sw for j in range(S)]).view(len(sw), S, T, *z0.shape[1:])
        rows_u8 = [torch.cat([R[w] for w in sw], dim=3)]
        for j in range(S):
            per = []
            for b, w in enumerate(sw):
                x = to_u8(dec(zff[b, j]))
                per.append(torch.cat([R[w][:1], x]))  # frame 0 = real frame 0
            rows_u8.append(torch.cat(per, dim=3))
        write_strip(rows_u8, path)
        videos[tag if tag != "extra" else f"extra_{k}"] = {"file": osp.relpath(path, out), "config": k, "rows": ["real"] + [f"sample {j}" for j in range(S)],
                       "windows": [{"index": int(w), "video_id": vids[w]} for w in sw]}
        log(f"wrote {path}")

    summary = {"split": "val", "windows": W, "val_windows_total": n_all, "video_ids": vids, "samples": S,
               "seeds": "sample j: eval_ak_test.ff_seed(video_id, j) (j = 0: crc32(video_id) = train_ak val seed), same for every config",
               "checkpoints": {"frameflow": ff_info["path"], "frameflow_step": ff_info["step"], "framenet": fn_info["path"], "framenet_step": fn_info["step"]},
               "trained_sampling": ff_info["sampling"], "baseline": bname, "best_lpips_ok": best, "best_any": best_any, "best_incl_supplementary": best_incl_supp,
               "best_schedule": best_sched, "long_from": long_from, "lpips_tol": args.lpips_tol,
               "notes": ["temp multiplies x0 inside FrameFlow._flow, so with fixed seeds a config depends only on sigma*temp (noise_scale)",
                         "guidance = CFG on the net output with the learned null_z condition (drop=True)",
                         "+ = supplementary config (finer noise scales / guidance, added after the grid showed a cliff above noise 0.5 and overshoot at g 2); not eligible for the main best pick",
                         "configs ending _pow2/_pow3 (tau_i = (i/N)^p) or _shift3/_shift6 (tau_i = t_i / (s - (s-1) t_i)) use a non-uniform "
                         "tau grid through a custom Euler loop identical to the official one otherwise (x-pred, v = (y^ - x)/(1 - tau), "
                         "clamp 0.05, tangent re-projection); _unif = the uniform grid through that loop (consistency check)",
                         "norm = final-sample ||log_z0(z^)/s_k|| / ||log_z0(z)/s_k|| (mean over windows and samples; only for configs run after it was added)",
                         "bootstrap: 10000 resamples over windows, percentile 95% CI; paired_* are per-window differences (a - b)",
                         f"FD-DINO on {W * T} frames per set (CLS of frames 1..32): only comparable within this table"],
               "references": refsum, "configs": res, "videos": videos, "total_s": round(time.time() - t_start)}
    json.dump(summary, open(osp.join(out, "results.json"), "w"), indent=1)
    write_md(summary, osp.join(out, "results.md"))
    log(f"done: best {best} (any {best_any}); {time.time() - t_start:.0f} s")
    os._exit(0)


def write_md(s, path):
    f2 = lambda b: f"{b['mean']:.2f} [{b['ci'][0]:.2f}, {b['ci'][1]:.2f}]"
    f4 = lambda b: f"{b['mean']:.4f} [{b['ci'][0]:.4f}, {b['ci'][1]:.4f}]"
    L = [f"# FrameFlow sampler sweep (val, {s['windows']} of {s['val_windows_total']} windows x {s['samples']} samples)", "",
         f"Checkpoint {s['checkpoints']['frameflow']} (step {s['checkpoints']['frameflow_step']}); trained sampling {s['trained_sampling']}.",
         f"Baseline = `{s['baseline']}`. Best by best-of-{s['samples']} latent error with LPIPS <= baseline + {s['lpips_tol']}: "
         f"`{s['best_lpips_ok']}` (any LPIPS: `{s['best_any']}`). 50-step reruns of: {', '.join(s['long_from'])}. "
         f"Including the supplementary (+) noise scales: `{s['best_incl_supplementary']}`.", ""]
    L += [f"| config | noise | g | steps | err best-of-{s['samples']} (deg) | err single | gap single-bo | spread (deg) | lat motion ratio | "
          "norm | LPIPS mean | LPIPS bo | pix motion | flicker | FD-DINO s0 | gen s |", "|" + "---|" * 16]
    for k, r in s["configs"].items():
        c = r["config"]
        L.append(f"| `{k}`{' +' if c.get('supplementary') else ''} | {c['noise_scale']:.2f} | {c['guidance']:g} | {c['steps']} | {f2(r['err_bo'])} | {f2(r['err_single'])} | "
                 f"{r['gap_single_minus_bo']['mean']:.3f} | {f2(r['spread'])} | {r['lat_move_ratio']['mean']:.3f} | "
                 f"{(format(r['norm_ratio']['mean'], '.3f') if 'norm_ratio' in r else '-')} | {f4(r['lpips'])} | "
                 f"{r['lpips_bo']['mean']:.4f} | {r['pix_move_ratio']['mean']:.3f} | {r['pix_flicker']['mean']:.4f} | {r['fd_dino_s0']:.2f} | "
                 f"{r['timing_s']['gen']:.0f} |")
    ref = s["references"]
    L += ["", "References (same windows):", "", "| method | latent err (deg) | lat motion ratio | LPIPS | pix motion | flicker | FD-DINO |", "|---|---|---|---|---|---|---|"]
    for m in ("freeze", "framenet", "truth"):
        r = ref[m]
        L.append(f"| {m} | {f2(r['err']) if 'err' in r else '-'} | {r['lat_move_ratio']['mean']:.3f} | {f4(r['lpips'])} | " if "lat_move_ratio" in r
                 else f"| {m} | - | - | {f4(r['lpips'])} | ")
        L[-1] += f"{r['pix_move_ratio']['mean']:.3f} | {r['pix_flicker']['mean']:.4f} | {r['fd_dino']:.2f} |"
    L.append(f"| real | - | 1 | - | 1 | {ref['real']['pix_flicker']['mean']:.4f} | real halves {ref['real']['fd_dino_real_halves']:.2f} |")
    L += ["", "Paired differences vs baseline (per window, mean [95% bootstrap CI]; * = CI excludes 0):", "",
          "| config | d err best-of | d err single | d LPIPS | d spread | d gap |", "|---|---|---|---|---|---|"]
    star = lambda b, n=3: f"{b['mean_diff']:+.{n}f} [{b['ci'][0]:+.{n}f}, {b['ci'][1]:+.{n}f}]" + ("*" if b["ci"][0] > 0 or b["ci"][1] < 0 else "")
    for k, r in s["configs"].items():
        if "paired_vs_baseline" in r:
            q = r["paired_vs_baseline"]
            L.append(f"| `{k}` | {star(q['err_bo'])} | {star(q['err_single'])} | {star(q['lpips'], 4)} | {star(q['spread'])} | {star(q['gap'])} |")
    L += ["", "Best-of vs FrameNet / freeze (per window):", "", "| config | err bo - FrameNet | err bo - freeze |", "|---|---|---|"]
    for k, r in s["configs"].items():
        L.append(f"| `{k}` | {star(r['paired_vs_framenet']['err_bo - framenet_err'])} | {star(r['paired_vs_freeze']['err_bo - freeze_err'])} |")
    L += ["", "Notes:"] + [f"- {n}" for n in s["notes"]]
    L += ["", "Videos (rows top to bottom: real, samples 0..3; frame 0 of every row = real frame 0; 5 windows side by side):"]
    for t, v in s["videos"].items():
        L.append(f"- {t}: `{v['file']}` ({v['config']}), windows {[w['video_id'] for w in v['windows']]}")
    open(path, "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
