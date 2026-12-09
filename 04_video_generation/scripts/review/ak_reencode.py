"""Re-encode refinement of Animal Kingdom I2V outputs through the frozen SE2 encoder/decoder (inference only, VAL windows).

Question: does passing generated frames back through SE2 (frame -> encode -> z' -> decode -> frame, n = 0..4 passes)
make them closer to the real frames?

Chain for one 33-frame clip (frame 0 = decoded encoder latent of real frame 0, refined the same way as frames 1..32):
    z_0 = generated / stored latents,  x_0 = D(z_0, 0)                                  (n = 0 = what the runs report)
    z_n = E(x_{n-1}) = f(encode_raw(x_{n-1}))   (clean re-encoded latent; used for drift / latent error)
    x_n = D(rot(z_n, e, a), a)                                                           n = 1..4
Variants (a = decoder angle in degrees; c20 = alpha 20 passed with NO noise; e = f(randn), one fixed noise per (window, frame), reused at every pass and
for every input type, i.e. SE2's cache_sampling_noise):
    a0   a = 0, no noise: plain re-encode / decode (= SE2 `reconstruct` without sampling)
    s85  SE2's own refinement loop (sphere/model.py generate / edit / interpolate: z = cos a f(E(x)) + sin a e,
         decoded with alpha = a; sampling_loop_angle defaults to the 85 deg init angle)
    s45, s20  the same loop at 45 / 20 deg;  c20  re-encode, decode(z, 20) without noise (alpha only)
Encoder exactly as scripts/ak_encode.py (bb.encode on [-1,1] frames, fp32 compute, no TF32); decoder as train_ak.py
(bb.decode(z, a) in bf16 autocast, null class, clamp(-1, 1)). Checkpoint sphere2-base-imagenet-256px / ep0299.pth.

Inputs per window: truth (decoded stored encoder latents), FrameNet final + val-best (one pass), FrameFlow 2 samples
(train_ak.sample_clip: x0 = sigma * rho-correlated noise from per-window generators seeded as eval_ak_test.ff_seed(vid, j),
x-pred clamp 0.05, 25 Euler steps). Windows: 48 VAL rows (manifest_final.csv split == val, random.Random(0).sample) and
16 TRAIN rows (random.Random(0).sample of split == train). TEST is never touched.

Metrics on frames 1..32 vs the real JPEG frames (eval_ak_test.pix_metrics, HalfLPIPS.full, train_ak.DinoFeats/frechet):
LPIPS, PSNR, SSIM, pixel motion ratio (sum_k |x_k - x_0| over the real one), pixel flicker (vs real), FD-DINO (pooled over
windows, FrameFlow samples scored as separate sets and averaged), latent drift geo(z_n, z_0) and latent error
geo(z_n, z_real). 95% percentile bootstrap over windows (eval_ak_test.Boot, paired n vs 0); FD-DINO CI by a GPU
bootstrap over windows (same resample indices for all n, so n - 0 is paired).

--mode noisedec (-> <out>/noisedec): NO re-encode; one matched noise+alpha decode of the predicted latents,
x_k = D(cos a_k z^_k + sin a_k e, a_k), e = ONE f(randn) per clip shared by all 32 frames (SE2's rotate-toward-noise,
not orthogonalised), frame 0 decoded clean; schedules d10/d20/d30 (constant) and r30/r45 (a_k = a_max k / 32).
Rows n=0 = plain decode, n=1 = noise+alpha decode.

  python 04_video_generation/scripts/review/ak_reencode.py                      # full run (GPU)
  python 04_video_generation/scripts/review/ak_reencode.py --mode noisedec      # matched noise+alpha decode schedules
  python 04_video_generation/scripts/review/ak_reencode.py --n_val 2 --n_train 1 --out /tmp/x   # smoke
"""
import argparse
import csv
import json
import os
import os.path as osp
import random
import sys
import time

import numpy as np
import torch

VID = osp.dirname(osp.dirname(osp.dirname(osp.abspath(__file__))))  # <repo>/04_video_generation: spherevideo/, halfsphere/, scripts/
REPO = osp.dirname(VID)  # repository root: sphere/, workspace/, _setup/ (repo-relative paths resolve here)
sys.path.insert(0, REPO)
sys.path.insert(0, VID)
sys.path.insert(0, osp.join(VID, "scripts"))
sys.path.insert(0, osp.join(VID, "scripts", "review"))

p = argparse.ArgumentParser()
p.add_argument("--fn_final", default="/fs/gamma-projects/audio/aryanvib/ak_runs/framenet_st/ckpt/final.pt")
p.add_argument("--fn_best", default="/fs/gamma-projects/audio/aryanvib/ak_runs/_evalcopy/framenet_step4000.pt")
p.add_argument("--ff", default="/fs/gamma-projects/audio/aryanvib/ak_runs/_evalcopy/frameflow_step6000.pt")
p.add_argument("--n_val", type=int, default=48)
p.add_argument("--n_train", type=int, default=16)
p.add_argument("--passes", type=int, default=4)
p.add_argument("--variants", nargs="+", default=["a0", "c20", "s20", "s45", "s85"])
p.add_argument("--enc_dtype", default="float32", choices=["float32", "bfloat16"])
p.add_argument("--dec_dtype", default="bfloat16", choices=["float32", "bfloat16"])
p.add_argument("--n_boot", type=int, default=10000)
p.add_argument("--fd_boot", type=int, default=200)
p.add_argument("--n_png", type=int, default=3)
p.add_argument("--mode", default="refine", choices=["refine", "noisedec"],
               help="refine = n re-encode passes; noisedec = ONE matched noise+alpha decode of the predicted latents (no re-encode)")
p.add_argument("--out", default="", help="default _setup/ucf/paper/review/ak_reencode (refine) or .../ak_reencode/noisedec")
a = p.parse_args()

# eval_ak_test / train_ak parse their own args at import time: give them dummy ones (read-only reuse, never edited)
_argv = sys.argv
sys.argv = [_argv[0], "--fn_run", "/nonexistent", "--ff_run", "/nonexistent", "--split", "val",
            "--n_boot", str(a.n_boot), "--n_boot_k", "200"]
import eval_ak_test as EA  # noqa: E402
sys.argv = _argv
TA = EA.TA
from ak_frames import load_window  # noqa: E402
from spherevideo.baselines import geo_deg  # noqa: E402
from spherevideo.frameflow import FrameFlow  # noqa: E402

dev = torch.device("cuda")
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
B = "/fs/gamma-projects/audio/aryanvib/datasets/animal_kingdom/se2_base256_fps8"
T = 32
STREAMS = ["truth", "fn_final", "fn_best", "ff_s0", "ff_s1"]
GROUPS = {"truth": ["truth"], "fn_final": ["fn_final"], "fn_best": ["fn_best"], "ff": ["ff_s0", "ff_s1"]}
NAMES = {"truth": "decoded truth", "fn_final": "FrameNet final", "fn_best": "FrameNet val-best (step 4000)",
         "ff": "FrameFlow step 6000 (2 samples)"}
ANG = {"a0": 0.0, "s85": 85.0, "s45": 45.0, "s20": 20.0, "c20": 20.0}  # decoder angle (deg)
NOISE = {"a0": False, "s85": True, "s45": True, "s20": True, "c20": False}  # c20: alpha passed only, no noise
# noisedec schedules (frame k = 1..32; frame 0 = conditioning frame, decoded clean): constant a, or ramp a_max * k / 32
SCHED = {"d10": ("const", 10.0), "d20": ("const", 20.0), "d30": ("const", 30.0), "r30": ("ramp", 30.0), "r45": ("ramp", 45.0)}
for _k, (_t, _a) in SCHED.items():
    ANG[_k], NOISE[_k] = _a, True
if a.mode == "noisedec":
    a.passes = 1
    if a.variants == p.get_default("variants"):
        a.variants = list(SCHED)
if not a.out:
    a.out = osp.join(REPO, "_setup/ucf/paper/review/ak_reencode" + ("/noisedec" if a.mode == "noisedec" else ""))
PNG_N = (0, 2, 4) if a.mode == "refine" else (0, 1)
PNG_STREAMS = ("truth", "fn_best", "ff_s0") if a.mode == "refine" else ("truth", "fn_final", "fn_best", "ff_s0")
DT = {"float32": torch.float32, "bfloat16": torch.bfloat16}
os.makedirs(a.out, exist_ok=True)
os.makedirs(osp.join(a.out, "png"), exist_ok=True)


# ============================================================================================================ windows
def windows():
    rows = list(csv.DictReader(open(osp.join(B, "manifest_final.csv"))))
    starts = {}
    for sh in sorted({r["shard"] for r in rows}):
        for v in json.load(open(osp.join(B, sh, "index.json")))["videos"]:
            starts[v["video_id"]] = v["start"]
    out = {}
    for split, n in (("val", a.n_val), ("train", a.n_train)):
        pool = [r for r in rows if r["split"] == split]
        sel = random.Random(0).sample(pool, n)
        for r in sel:
            r["offset"] = int(r["offset"])
            r["f0"] = r["offset"] - starts[r["video_id"]]
        out[split] = sel
    assert not ({r["video_id"] for r in out["val"]} & {r["video_id"] for r in out["train"]})
    return out


mm = {}


def latents(r):
    sh = r["shard"]
    if sh not in mm:
        f = osp.join(B, sh, "latents.f16")
        mm[sh] = np.memmap(f, dtype=np.float16, mode="r", shape=(osp.getsize(f) // (256 * 384 * 2), 256, 384))
    return torch.from_numpy(np.array(mm[sh][r["offset"]:r["offset"] + T + 1])).float()


# ============================================================================================================ models
def load(path):  # as scripts/review/ak_flow_diag.py load()
    ck = torch.load(path, map_location="cpu", weights_only=False)
    ar = ck["args"]
    ff = FrameFlow(ck["s_k"], aug_max=0.0, cond_drop=0.0, tau_mode="logit", noise_rho=ar["noise_rho"], cons_w=0.0,
                   mode=ar["model"], tau_uniform_frac=ar["tau_uniform_frac"], grad_ckpt=False, patch=ar["patch"],
                   width=ar["width"], depth=ar["depth"], heads=ar["heads"], dropout=0.0)
    ff.load_state_dict({k: v.float() for k, v in ck["net"].items()})
    return ff.to(dev).eval(), ar, ck.get("step")


from halfsphere.backbone import SE2Backbone  # noqa: E402
from halfsphere.metrics import HalfLPIPS  # noqa: E402

bb = SE2Backbone.from_checkpoint("sphere2-base-imagenet-256px", ckpt_fname="ep0299.pth", dev_dir="workspace", device=dev,
                                 compute_dtype=torch.float32)
assert bb.image_size == 256


@torch.no_grad()
def enc(x):  # [F,3,H,W] in [-1,1] -> f(encode_raw) on the sphere (= ak_encode.py's bb.encode)
    bb.compute_dtype = DT[a.enc_dtype]
    return bb.encode(x)


@torch.no_grad()
def dec(z, ang):  # train_ak: bb.decode(z, angle) in bf16, clamp(-1, 1)
    bb.compute_dtype = DT[a.dec_dtype]
    return bb.decode(z, ang).float().clamp(-1, 1)


@torch.no_grad()
def bench():
    """ms/frame of one refinement pass (encode + decode) at batch 33 and 66, CUDA-synchronised."""
    x = torch.rand(66, 3, 256, 256, device=dev) * 2 - 1
    z = enc(x[:33])
    res = {}
    for bs in (33, 66):
        xb = x[:bs]
        zb = z.repeat(2, 1, 1)[:bs]
        for name, fn in (("enc_" + a.enc_dtype, lambda: enc(xb)), ("dec_" + a.dec_dtype, lambda: dec(zb, 0.0)),
                         ("pass", lambda: dec(enc(xb), 0.0))):
            for _ in range(2):
                fn()
            torch.cuda.synchronize()
            t0 = time.time()
            for _ in range(5):
                fn()
            torch.cuda.synchronize()
            res[f"{name}_bs{bs}_ms_per_frame"] = round((time.time() - t0) / 5 / bs * 1000, 3)
    other = "bfloat16" if a.enc_dtype == "float32" else "float32"
    saved = a.enc_dtype
    a.enc_dtype = other
    for _ in range(2):
        enc(x[:33])
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(5):
        enc(x[:33])
    torch.cuda.synchronize()
    res[f"enc_{other}_bs33_ms_per_frame"] = round((time.time() - t0) / 5 / 33 * 1000, 3)
    a.enc_dtype = saved
    res["gpu"] = torch.cuda.get_device_name(0)
    return res


# ============================================================================================================ main loop
def gen_streams(models, r, z):
    z0 = z[:1].to(dev)
    out = {"truth": z[1:].to(dev)}
    with torch.no_grad():
        for name in ("fn_final", "fn_best"):
            m, ar = models[name]
            with EA.Role(ar):
                out[name] = TA.sample_clip(m, z0, None, T)[0].float()
        m, ar = models["ff"]
        seeds = [EA.ff_seed(r["video_id"], j) for j in range(2)]
        with EA.Role(ar):
            zz = TA.sample_clip(m, z0.expand(2, -1, -1).contiguous(), seeds, T).float()
        out["ff_s0"], out["ff_s1"] = zz[0], zz[1]
    return out


def main():
    t_start = time.time()
    W = windows()
    timing = bench()
    print("timing", json.dumps(timing), flush=True)
    models = {}
    info = {}
    for name, path in (("fn_final", a.fn_final), ("fn_best", a.fn_best), ("ff", a.ff)):
        m, ar, step = load(path)
        models[name] = (m, ar)
        info[name] = {"path": path, "step": step, "model": ar["model"],
                      "sampling": {k: ar.get(k) for k in ("sigma", "noise_rho", "clamp", "val_steps", "val_guidance", "val_temp")}}
        print(name, info[name], flush=True)
    assert info["ff"]["model"] == "flow" and info["fn_final"]["model"] == info["fn_best"]["model"] == "framenet"
    lp = HalfLPIPS(dev)
    dino = TA.DinoFeats(dev)
    V, N = a.variants, a.passes + 1
    keys = ["lpips", "psnr", "ssim", "move", "lat_err", "drift"]
    # store[split][metric] -> [W, S, V, N, T] ; flicker [W, S, V, N]; dino [W, S, V, N, T, 384] fp16
    store, real_store = {}, {}
    pngs = {}
    for split, rows in W.items():
        nW = len(rows)
        st = {k: np.zeros((nW, len(STREAMS), len(V), N, T), np.float32) for k in keys}
        st["flicker"] = np.zeros((nW, len(STREAMS), len(V), N), np.float32)
        st["dino"] = np.zeros((nW, len(STREAMS), len(V), N, T, 384), np.float16)
        rs = {"move": np.zeros((nW, T), np.float32), "flicker": np.zeros(nW, np.float32),
              "dino": np.zeros((nW, T, 384), np.float16)}
        for wi, r in enumerate(rows):
            tw = time.time()
            z = latents(r)
            real = load_window(r["video_id"], r["f0"], range(T + 1)).to(dev).float() / 127.5 - 1
            zr = z.to(dev)
            rs["move"][wi] = ((real[1:] - real[:1]).abs().mean(dim=(1, 2, 3)) / 2).cpu().numpy()
            rs["flicker"][wi] = float((real[1:] - real[:-1]).abs().mean() / 2)
            rs["dino"][wi] = dino(real[1:]).numpy().astype(np.float16)
            # sanity: encoder reproduces the stored latents from the real JPEG frames; re-encode gap of decoded truth
            # with the bf16 decoder (as used) and an fp32 decoder; one bf16-encoder pass for comparison
            zre = enc(real)
            gap16 = enc(dec(zr, 0.0))
            sv = a.dec_dtype
            a.dec_dtype = "float32"
            gap32 = enc(dec(zr, 0.0))
            a.dec_dtype = sv
            sv = a.enc_dtype
            a.enc_dtype = "bfloat16"
            gapb = enc(dec(zr, 0.0))
            a.enc_dtype = sv
            for k, zz in (("enc_real_vs_stored", zre), ("gap_dec_bf16", gap16), ("gap_dec_fp32", gap32), ("gap_enc_bf16", gapb)):
                rs.setdefault(k, np.zeros((nW, T + 1), np.float32))[wi] = geo_deg(zz, zr).cpu().numpy()
            zs = gen_streams(models, r, z)
            g = torch.Generator(device=dev).manual_seed(int(EA.ff_seed(r["video_id"], 7)))
            e = bb.noise_like(torch.empty(T + 1, *bb.latent_shape, device=dev), generator=g)
            if a.mode == "noisedec":  # ONE noise sample per clip, shared by all frames (and all inputs)
                g1 = torch.Generator(device=dev).manual_seed(int(EA.ff_seed(r["video_id"], 8)))
                e = bb.noise_like(torch.empty(1, *bb.latent_shape, device=dev), generator=g1).expand(T + 1, -1, -1)
            keep_png = split == "val" and wi < a.n_png
            for si, s in enumerate(STREAMS):
                zc = torch.cat([zr[:1], zs[s]])
                x0 = dec(zc, 0.0)
                base = {"x": x0, "z": zc}
                for vi, v in enumerate(V):
                    ang = ANG[v]
                    x, zn = x0, zc
                    for n in range(N):
                        if n > 0 and a.mode == "noisedec":
                            # SE2's own rotate-toward-noise (sphere/model.py training + spherify, halfsphere rotate):
                            # cos a z + sin a e, e = f(randn), NOT orthogonalised; decoder told the same a (per frame)
                            kk = torch.arange(T + 1, device=dev, dtype=torch.float32)
                            typ, amax = SCHED[v]
                            ak = torch.full_like(kk, amax) if typ == "const" else amax * kk / T
                            ak[0] = 0.0  # frame 0 = conditioning frame, decoded clean (as n = 0)
                            zin = bb.rotate(zc, e, ak)
                            x = dec(zin, ak)
                            zn = zin  # 'drift' = applied rotation, 'lat_err' = error of the noised latent
                        elif n > 0:
                            zn = enc(x)
                            zin = bb.rotate(zn, e, ang) if NOISE[v] else zn
                            x = dec(zin, ang)
                        if keep_png and s in PNG_STREAMS and n in PNG_N:
                            pngs.setdefault((wi, v), {})[(s, n)] = ((x[[1, 16, 32]] + 1) * 127.5).round().clamp(0, 255).byte().cpu()
                        if n == 0 and vi > 0:  # n = 0 is identical for every variant: copy
                            for k in keys:
                                st[k][wi, si, vi, 0] = st[k][wi, si, 0, 0]
                            st["flicker"][wi, si, vi, 0] = st["flicker"][wi, si, 0, 0]
                            st["dino"][wi, si, vi, 0] = st["dino"][wi, si, 0, 0]
                            continue
                        pm = EA.pix_metrics(x, real, lp)
                        for k in ("lpips", "psnr", "ssim", "move"):
                            st[k][wi, si, vi, n] = pm[k].float().cpu().numpy()
                        st["flicker"][wi, si, vi, n] = float(pm["flicker"])
                        st["lat_err"][wi, si, vi, n] = geo_deg(zn[1:], zr[1:]).cpu().numpy()
                        st["drift"][wi, si, vi, n] = geo_deg(zn[1:], base["z"][1:]).cpu().numpy()
                        st["dino"][wi, si, vi, n] = dino(x[1:]).numpy().astype(np.float16)
                if keep_png:
                    pngs.setdefault((wi, "real"), {})["real"] = ((real[[1, 16, 32]] + 1) * 127.5).round().clamp(0, 255).byte().cpu()
            print(f"{split} {wi + 1}/{nW} {r['video_id']} f0={r['f0']} jump={r.get('has_jump')} "
                  f"lpips n0..{N - 1} (a0, ff_s0): {np.round(st['lpips'][wi, 3, 0].mean(-1), 4).tolist()} "
                  f"{time.time() - tw:.1f}s (total {(time.time() - t_start) / 60:.1f} min)", flush=True)
        store[split], real_store[split] = st, rs
    np.savez_compressed(osp.join(a.out, "per_window.npz"),
                        **{f"{sp}_{k}": v for sp in store for k, v in store[sp].items() if k != "dino"},
                        **{f"{sp}_real_{k}": v for sp in real_store for k, v in real_store[sp].items() if k != "dino"})
    res = summarise(W, store, real_store, timing, info)
    res["runtime_min"] = round((time.time() - t_start) / 60, 2)
    json.dump(res, open(osp.join(a.out, "results.json"), "w"), indent=1)
    write_table(res)
    (write_pngs if a.mode == "refine" else write_pngs_noisedec)(W, pngs)
    print(f"done in {res['runtime_min']} min -> {a.out}", flush=True)


# ============================================================================================================ stats
def real_stats(R):  # real features -> (mean, trace(cov), cov^1/2) for frechet_t
    mu = R.mean(0)
    c = R - mu
    s = c.T @ c / (R.shape[0] - 1)
    l, Q = torch.linalg.eigh(s)
    return mu, torch.trace(s), (Q * l.clamp_min(0).sqrt()) @ Q.T


def frechet_t(A, rst):  # torch fp64 Frechet distance (bootstrap only); point estimates use train_ak.frechet
    mu2, tr2, h = rst
    mu1 = A.mean(0)
    ca = A - mu1
    s1 = ca.T @ ca / (A.shape[0] - 1)
    ev = torch.linalg.eigvalsh(h @ s1 @ h).clamp_min(0)  # eig(S2^1/2 S1 S2^1/2) = eig(S1 S2)
    return float((mu1 - mu2).square().sum() + torch.trace(s1) + tr2 - 2 * ev.sqrt().sum())


def summarise(W, store, real_store, timing, info):
    V, N = a.variants, a.passes + 1
    res = {"question": "re-encode refinement (frame -> SE2 encode -> decode, n passes) vs real frames, frames 1..32",
           "windows": {sp: [{"video_id": r["video_id"], "shard": r["shard"], "offset": r["offset"], "f0": r["f0"],
                             "chunk_idx": r["chunk_idx"], "has_jump": r.get("has_jump")} for r in rows] for sp, rows in W.items()},
           "variants": {v: {"angle_deg": ANG[v], "noise": NOISE[v]} for v in V}, "passes": list(range(N)),
           "models": info, "timing": timing, "enc_dtype": a.enc_dtype, "dec_dtype": a.dec_dtype,
           "se2": "sphere2-base-imagenet-256px/ep0299.pth", "mode": a.mode, "splits": {}}
    if a.mode == "noisedec":
        res["question"] = ("matched noise+alpha decode WITHOUT re-encode: x = D(cos a_k z^_k + sin a_k e, a_k), e = ONE f(randn) "
                           "per clip shared by all frames; n=1 = that decode, n=0 = plain decode; frame 0 decoded clean")
        res["variants"] = {v: {"schedule": SCHED[v][0], "angle_deg": SCHED[v][1], "noise": True} for v in V}
    for split, st in store.items():
        rs = real_store[split]
        nW = st["lpips"].shape[0]
        bt = EA.Boot(nW, 12345)
        fdI = torch.as_tensor(bt.I[:a.fd_boot], device=dev)
        Fr = torch.as_tensor(rs["dino"].astype(np.float64), device=dev)
        Frn = rs["dino"].astype(np.float64)
        out = {"real": {"pix_flicker": float(rs["flicker"].mean()), "pix_move_mean": float(rs["move"].mean())}}
        R = Frn
        fdc = {}
        rc = [real_stats(Fr[I].reshape(-1, 384)) for I in fdI]
        out["real"]["fd_dino_split_half_floor"] = TA.frechet(R[0::2].reshape(-1, 384), R[1::2].reshape(-1, 384)) if nW >= 4 else None
        # bootstrap self-check: frechet_t on the full set == train_ak.frechet (first n=0 truth cell)
        F0 = st["dino"][:, 0, 0, 0].astype(np.float64).reshape(-1, 384)
        out["fd_impl_check"] = {"train_ak_frechet": TA.frechet(F0, Frn.reshape(-1, 384)),
                                "frechet_t": frechet_t(torch.as_tensor(F0, device=dev), real_stats(Fr.reshape(-1, 384)))}
        for k in ("enc_real_vs_stored", "gap_dec_bf16", "gap_dec_fp32", "gap_enc_bf16"):
            out["real"][k + "_deg"] = {"frame0": float(rs[k][:, 0].mean()), "frames1_32": bt.mean(rs[k][:, 1:].mean(1))}
        for g, members in GROUPS.items():
            ix = [STREAMS.index(m) for m in members]
            out[g] = {}
            for vi, v in enumerate(V):
                cell = {}
                pw = {k: st[k][:, ix, vi].mean(axis=1) for k in ("lpips", "psnr", "ssim", "move", "lat_err", "drift")}  # [W,N,T]
                flick = st["flicker"][:, ix, vi].mean(axis=1)  # [W,N]
                # FD per member then averaged; bootstrap per member then averaged per resample (paired across n)
                fd_pt = np.zeros(N)
                fd_bs = np.zeros((a.fd_boot, N))
                for si in ix:
                    for n in range(N):
                        key = (si, 0, 0) if n == 0 else (si, vi, n)  # n = 0 is the same for every variant
                        if key not in fdc:
                            Fg = st["dino"][:, si, vi, n].astype(np.float64)
                            Fgt = torch.as_tensor(Fg, device=dev)
                            fdc[key] = (TA.frechet(Fg.reshape(-1, 384), Frn.reshape(-1, 384)),
                                        np.array([frechet_t(Fgt[I].reshape(-1, 384), rc[b]) for b, I in enumerate(fdI)]))
                        fd_pt[n] += fdc[key][0] / len(ix)
                        fd_bs[:, n] += fdc[key][1] / len(ix)
                for n in range(N):
                    c = {}
                    for k in ("lpips", "psnr", "ssim", "lat_err", "drift"):
                        v_w = pw[k][:, n].mean(-1)  # mean over k, per window
                        c[k] = bt.mean(v_w)
                        if n > 0 and k in ("lpips", "psnr", "ssim", "lat_err"):
                            c[k + "_vs_n0"] = bt.paired(v_w, pw[k][:, 0].mean(-1))
                    c["pix_move_ratio"] = bt.ratio(pw["move"][:, n].sum(-1), rs["move"].sum(-1))
                    c["pix_flicker"] = bt.mean(flick[:, n])
                    c["pix_flicker_over_real"] = float(flick[:, n].mean() / rs["flicker"].mean())
                    if n > 0:
                        c["pix_flicker_vs_n0"] = bt.paired(flick[:, n], flick[:, 0])
                        c["pix_move_ratio_vs_n0"] = {"mean_diff": float(pw["move"][:, n].sum() / rs["move"].sum() - pw["move"][:, 0].sum() / rs["move"].sum()),
                                                     "ci": [float(x) for x in np.percentile(
                                                         pw["move"][:, n].sum(-1)[bt.I].sum(1) / rs["move"].sum(-1)[bt.I].sum(1)
                                                         - pw["move"][:, 0].sum(-1)[bt.I].sum(1) / rs["move"].sum(-1)[bt.I].sum(1), [2.5, 97.5])]}
                    c["fd_dino"] = {"mean": float(fd_pt[n]), "ci": [float(x) for x in np.percentile(fd_bs[:, n], [2.5, 97.5])]}
                    if n > 0:
                        d = fd_bs[:, n] - fd_bs[:, 0]
                        c["fd_dino_vs_n0"] = {"mean_diff": float(fd_pt[n] - fd_pt[0]), "ci": [float(x) for x in np.percentile(d, [2.5, 97.5])]}
                    c["lpips_k"] = EA.r4(pw["lpips"][:, n].mean(0)[[0, 7, 15, 31]])
                    cell[str(n)] = c
                out[g][v] = cell
            # FrameFlow: best-of-2 LPIPS (oracle per window) per n, a0 only for reference
            if g == "ff":
                out[g]["best_of_2_lpips"] = {v: [float(st["lpips"][:, ix, V.index(v), n].mean(-1).min(1).mean()) for n in range(N)] for v in V}
        res["splits"][split] = out
        print(f"summarised {split}", flush=True)
    return res


def fmt(c, k, nd=4):
    m = c[k]
    return f"{m['mean']:.{nd}f} [{m['ci'][0]:.{nd}f}, {m['ci'][1]:.{nd}f}]"


def fmtd(c, k, nd=4):
    if k not in c:
        return "--"
    m = c[k]
    return f"{m['mean_diff']:+.{nd}f} [{m['ci'][0]:+.{nd}f}, {m['ci'][1]:+.{nd}f}]"


def write_table(res):
    L = ["# AK re-encode refinement (frame -> SE2 encode -> decode, n passes)", "",
         f"SE2 {res['se2']}; encoder {res['enc_dtype']} (as ak_encode.py), decoder {res['dec_dtype']} (as train_ak.py), "
         "null class, clamp(-1,1). Frames 1..32 vs real; frame 0 refined the same way. "
         "Variants: a0 = re-encode + decode at angle 0 (no noise); c20 = re-encode, decode with alpha 20 but no noise; "
         "s20 / s45 / s85 = SE2's sampling-loop refinement (cos a f(E(x)) + sin a e with a fixed cached noise e, decoded with "
         "alpha = a; 85 = SE2's default loop angle in generate/edit).", "",
         "Cells: mean [95% bootstrap CI over windows]; deltas are paired (n - n0) per window. FrameFlow = mean over its 2 samples "
         "(FD: per-sample FD averaged). Motion = pixel-motion ratio vs real; flicker = generated pixel flicker / real flicker.", ""]
    if a.mode == "noisedec":
        L[0] = "# AK matched noise+alpha decode (no re-encode)"
        L[2] = (f"SE2 {res['se2']}, decoder {res['dec_dtype']} (as train_ak.py), null class, clamp(-1,1). For each predicted "
                "frame k = 1..32: z' = cos(a_k) z^_k + sin(a_k) e (SE2's own rotate-toward-noise: no tangent "
                "orthogonalisation, as sphere/model.py spherify / training and halfsphere.geometry.rotate), e = ONE "
                "f(randn) per clip shared by all frames and all inputs; x_k = D(z', a_k). Frame 0 decoded clean. "
                "Schedules: dXX = constant a, rXX = ramp a_k = a_max k / 32. Rows n=0 = plain decode, n=1 = noise+alpha "
                "decode (one decode, same cost as plain decode). 'latent err' / 'drift' at n=1 are of the noised latent "
                "(drift = applied rotation).")
    tm = res["timing"]
    ek, dk = f"enc_{res['enc_dtype']}_bs33_ms_per_frame", f"dec_{res['dec_dtype']}_bs33_ms_per_frame"
    L += [f"Per-pass cost on {tm['gpu']}: encode ({res['enc_dtype']}) {tm[ek]} ms/frame, "
          f"decode ({res['dec_dtype']}) {tm[dk]} ms/frame, "
          f"full pass {tm['pass_bs33_ms_per_frame']} ms/frame at batch 33 ({tm['pass_bs66_ms_per_frame']} at batch 66).", ""]
    for split in ("val", "train"):
        if split not in res["splits"]:
            continue
        S = res["splits"][split]
        nW = len(res["windows"][split])
        L += [f"## {split.upper()} ({nW} windows)", "",
              f"Real pixel flicker {S['real']['pix_flicker']:.4f}; real split-half FD-DINO floor "
              f"{S['real']['fd_dino_split_half_floor'] if S['real']['fd_dino_split_half_floor'] is None else round(S['real']['fd_dino_split_half_floor'], 1)}.", "",
              "Encoder / re-encode sanity (geodesic deg to the stored latent, frames 1..32 mean [CI]): "
              + "; ".join(f"{k} {fmt(S['real'][k + '_deg'], 'frames1_32', 2)}" for k in
                          ("enc_real_vs_stored", "gap_dec_bf16", "gap_dec_fp32", "gap_enc_bf16"))
              + f". FD impl check: train_ak.frechet {S['fd_impl_check']['train_ak_frechet']:.3f} vs bootstrap frechet_t "
              f"{S['fd_impl_check']['frechet_t']:.3f}.", ""]
        for v in res["variants"]:
            L += [f"### variant {v} (angle {res['variants'][v]['angle_deg']:.0f} deg, noise {'on' if res['variants'][v]['noise'] else 'off'})", "",
                  "| input | n | LPIPS | dLPIPS vs n0 | PSNR | dPSNR vs n0 | SSIM | FD-DINO | dFD vs n0 | motion | flicker/real | latent err deg | drift deg |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
            for g in GROUPS:
                for n in res["passes"]:
                    c = S[g][v][str(n)]
                    fd = c["fd_dino"]
                    fdd = c.get("fd_dino_vs_n0")
                    L.append(f"| {NAMES[g] if n == 0 else ''} | {n} | {fmt(c, 'lpips')} | {fmtd(c, 'lpips_vs_n0')} | "
                             f"{fmt(c, 'psnr', 2)} | {fmtd(c, 'psnr_vs_n0', 2)} | {c['ssim']['mean']:.4f} | "
                             f"{fd['mean']:.1f} [{fd['ci'][0]:.1f}, {fd['ci'][1]:.1f}] | "
                             f"{fmtd(c, 'fd_dino_vs_n0', 1)} | "
                             f"{c['pix_move_ratio']['mean']:.3f} | {c['pix_flicker_over_real']:.3f} | "
                             f"{c['lat_err']['mean']:.2f} | {c['drift']['mean']:.2f} |")
            L.append("")
        if "best_of_2_lpips" in S["ff"]:
            L += ["FrameFlow best-of-2 LPIPS by n: " + "; ".join(f"{v}: " + ", ".join(f"{x:.4f}" for x in xs)
                                                          for v, xs in S["ff"]["best_of_2_lpips"].items()), ""]
    open(osp.join(a.out, "table.md"), "w").write("\n".join(L) + "\n")


def write_pngs(W, pngs):
    from PIL import Image, ImageDraw
    cols = [("truth", "truth"), ("fn_best", "FrameNet best"), ("ff_s0", "FrameFlow s0")]
    for wi in range(min(a.n_png, len(W["val"]))):
        r = W["val"][wi]
        real = pngs[(wi, "real")]["real"]
        for v in a.variants:
            P = pngs[(wi, v)]
            S, lab, top = 256, 70, 40
            img = Image.new("RGB", (lab + 9 * S, top + 4 * S), "white")
            d = ImageDraw.Draw(img)
            for ci, (s, nm) in enumerate(cols):
                d.text((lab + ci * 3 * S + 8, 4), f"{nm}: frames 1 / 16 / 32", fill="black")
            for ri, (rn, src) in enumerate((("real", None), ("n=0", 0), ("n=2", 2), ("n=4", 4))):
                d.text((6, top + ri * S + S // 2), rn, fill="black")
                for ci, (s, _) in enumerate(cols):
                    fr = real if src is None else P[(s, src)]
                    for j in range(3):
                        img.paste(Image.fromarray(fr[j].permute(1, 2, 0).numpy()), (lab + (ci * 3 + j) * S, top + ri * S))
            d.text((lab + 8, 22), f"{r['video_id']} f0={r['f0']} variant {v} (angle {ANG[v]:.0f})", fill="black")
            img.save(osp.join(a.out, "png", f"val{wi}_{r['video_id']}_{v}.png"))


def write_pngs_noisedec(W, pngs):
    """One sheet per window: rows real / plain decode / each schedule; columns = input x frames 1, 16, 32."""
    from PIL import Image, ImageDraw
    cols = [(s, nm) for s, nm in (("truth", "truth"), ("fn_final", "FrameNet final"), ("fn_best", "FrameNet best"),
                                  ("ff_s0", "FrameFlow s0")) if s in PNG_STREAMS]
    for wi in range(min(a.n_png, len(W["val"]))):
        r = W["val"][wi]
        rows = [("real", None, None), ("plain decode", a.variants[0], 0)] + [
            (f"{v} ({SCHED[v][0]} {SCHED[v][1]:.0f})", v, 1) for v in a.variants]
        S, lab, top = 256, 110, 40
        img = Image.new("RGB", (lab + 3 * len(cols) * S, top + len(rows) * S), "white")
        d = ImageDraw.Draw(img)
        for ci, (s, nm) in enumerate(cols):
            d.text((lab + ci * 3 * S + 8, 4), f"{nm}: frames 1 / 16 / 32", fill="black")
        d.text((lab + 8, 22), f"{r['video_id']} f0={r['f0']} matched noise+alpha decode (no re-encode)", fill="black")
        for ri, (rn, v, n) in enumerate(rows):
            d.text((6, top + ri * S + S // 2), rn, fill="black")
            for ci, (s, _) in enumerate(cols):
                fr = pngs[(wi, "real")]["real"] if v is None else pngs[(wi, v)][(s, n)]
                for j in range(3):
                    img.paste(Image.fromarray(fr[j].permute(1, 2, 0).numpy()), (lab + (ci * 3 + j) * S, top + ri * S))
        img.save(osp.join(a.out, "png", f"val{wi}_{r['video_id']}_noisedec.png"))


if __name__ == "__main__":
    main()
