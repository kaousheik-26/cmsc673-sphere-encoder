import argparse
import json
import os
import os.path as osp
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

VID = osp.dirname(osp.dirname(osp.abspath(__file__)))  # <repo>/04_video_generation: spherevideo/, halfsphere/, scripts/
REPO = osp.dirname(VID)  # repository root: sphere/, workspace/, _setup/ (repo-relative paths resolve here)
sys.path.insert(0, REPO)
sys.path.insert(0, VID)
sys.path.insert(0, osp.join(VID, "scripts"))
from ak_frames import load_window
from spherevideo.baselines import geo_deg
from spherevideo.predict import log_map

OVERFIT = "/mnt/data1tb/aryan/misc/sphere/ak/meta/overfit25_whole.json"
KINDS = ("framenet_pf", "frameflow_pf", "framenet_ar", "frameflow_ar", "frameflow_car")


def detect(ck):
    m = ck.get("model")
    if m in KINDS:
        return m
    keys = set(ck["net"])
    if any(k.startswith("planner.") for k in keys):
        return "frameflow_ar"
    if "inp_z.weight" in keys:
        return "frameflow_pf"
    if "inp0.weight" in keys or "pos_t" in keys:
        return "framenet_ar"
    return "framenet_pf"


def build(kind, ck, dev):
    ra, s_k = ck["args"], ck["s_k"]
    if kind == "framenet_pf":
        from spherevideo.framenet_pf import FrameNetPF
        net = FrameNetPF(s_k, width=ra["width"], depth=ra["depth"], heads=ra["heads"], param=ra.get("param", "tangent"),
                         head_init=ra.get("head_init", "normal"))
    elif kind == "frameflow_pf":
        from spherevideo.frameflow_pf import FrameFlowPF
        net = FrameFlowPF(s_k, width=ra["width"], depth=ra["depth"], heads=ra["heads"], head_init=ra.get("head_init", "normal"))
    elif kind == "frameflow_car":
        from spherevideo.frameflow_car import FrameFlowCAR
        net = FrameFlowCAR(s_k, C=ra["C"], n_ctx=ra["n_ctx"], width=ra["width"], depth=ra["depth"], heads=ra["heads"],
                           head_init=ra.get("head_init", "normal"))
    elif kind == "framenet_ar":
        from spherevideo.framenet_ar import FrameNetAR
        arch = ck.get("arch") or {"width": ra["width"], "depth": ra["depth"], "heads": ra["heads"],
                                  "head_init": ra.get("head_init", "normal"), "noise_cond": bool(ra.get("ctx_noise_cond", 1))}
        net = FrameNetAR(s_k, grad_ckpt=False, **arch)
    else:
        from spherevideo.frameflow_ar import FrameFlowAR
        net = FrameFlowAR(s_k, width=ra["width"], depth=ra["depth"], heads=ra["heads"], patch=ra["patch"],
                          head_width=ra["head_width"], head_depth=ra["head_depth"], head_heads=ra["head_heads"],
                          pred=ra["pred"], head_residual=bool(ra["head_residual"]), head_init=ra["head_init"],
                          ctx_fsq=ra["ctx_fsq"], fsq_scale=ra["fsq_scale"], grad_ckpt=False, xclamp=ra["xclamp"])
    if ck.get("net") is not None:
        net.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in ck["net"].items()})
    return net.to(dev).eval().requires_grad_(False)


def make_generator(kind, ck, net, seed, dev):
    ra = ck["args"]
    T = int(ra.get("T", 32))
    if kind == "framenet_pf":
        return lambda z0, ids: net.sample(z0, T, chunk=T).float()
    if kind == "framenet_ar":
        sig, kv = float(ra.get("rollout_sigma", 0.0)), bool(ra.get("kv_cache", 1))

        def gen(z0, ids):
            g = torch.Generator(device=dev).manual_seed(int(seed) * 1_000_003 + int(ids[0])) if sig > 0 else None
            return net.rollout(z0, T, sigma=sig, kv_cache=kv, generator=g).float()
        return gen
    if kind == "frameflow_pf":
        from spherevideo.frameflow_pf import FrameFlowPF
        kw = ck.get("sampler") or dict(steps=ra["sample_steps"], guidance=ra["guidance"], grid_power=ra["grid_power"], method=ra["sampler"])
        es, sigma, chunk = int(ra.get("eval_seed", 0)), float(ra.get("sigma", 1.0)), int(ra.get("sample_chunk", 256))
        kT = torch.arange(1, T + 1, device=dev)

        def noise(z0, wid):
            g = torch.Generator(device=dev).manual_seed(((es * 1009 + int(seed)) * 1_000_003 + int(wid)) % (2**63 - 1))
            return FrameFlowPF.noise(z0.float()[None].expand(T, *z0.shape).contiguous(), sigma, g)

        def gen(z0, ids):
            out = []
            for b in range(z0.shape[0]):
                zh, _ = net.sample(z0[b][None].expand(T, *z0.shape[1:]).contiguous(), kT, noise(z0[b], ids[b]), chunk=chunk, **kw)
                out.append(zh.float())
            return torch.stack(out)
        return gen
    if kind == "frameflow_car":  # same fixed per-(window, seed) noise as car_rollout in train_ak_car_flow.py
        import math
        kw = ck.get("sampler") or dict(steps=ra["sample_steps"], guidance=ra["guidance"], grid_power=ra["grid_power"], method=ra["sampler"])
        es, rho, sigma = int(ra.get("eval_seed", 0)), float(ra["rho"]), float(ra.get("sigma", 1.0))
        c_own = math.sqrt(max(0.0, 1 - rho ** 2))

        def gen(z0, ids):
            gens = [torch.Generator(device=dev).manual_seed(((es * 1009 + int(seed)) * 1_000_003 + int(w)) % (2**63 - 1)) for w in ids]
            shp = tuple(z0.shape[1:])
            draw = lambda n: torch.stack([torch.randn((n, *shp), device=dev, generator=g) for g in gens])
            shared = draw(1) if ra.get("rho_clip", 1) else None

            def nf(j, a):
                own = draw(net.C)
                sh = shared if shared is not None else draw(1)
                return sigma * net.tan(a, rho * sh + c_own * own)
            return net.rollout(z0.float(), T, nf, sig=float(ra.get("ctx_sig_eval", 0.0)), **kw).float()
        return gen
    es = int(ra.get("eval_seed", 0))

    def gen(z0, ids):
        gs = [torch.Generator(device=dev).manual_seed(es * 1_000_003 + int(seed) * 100_003 + int(i)) for i in ids]
        return net.sample(z0.float(), T, steps=ra["sample_steps"], guidance=ra["guidance"], generator=gs, temp=ra["temp"],
                          method=ra["sampler"], power=ra["grid_power"], ctx_sigma=ra["infer_ctx_noise"],
                          kv_cache=bool(ra["kv_cache"]), cfg_zero_star=bool(ra["cfg_zero_star"])).float()
    return gen


def sphere_map(z0, paths):
    P = torch.cat(paths)
    V = log_map(z0[None].expand_as(P), P).flatten(1).double()
    w, U = torch.linalg.eigh(V @ V.T)
    w, U = w.flip(0).clamp_min(0), U.flip(1)
    c = U[:, :2] * w[:2].sqrt()
    d = c / c.norm(dim=1, keepdim=True).clamp_min(1e-12)
    r = geo_deg(z0[None].expand_as(P), P).double()
    xy = d * r[:, None]
    return [[[round(float(u), 2), round(float(v), 2)] for u, v in q] for q in xy.split([p.shape[0] for p in paths])], round(float(w[:2].sum() / w.sum().clamp_min(1e-12)), 3)


def dir_deg(z0, zt, zh):
    T = zt.shape[0]
    th = log_map(z0[None].expand_as(zh), zh).reshape(T, -1)
    tr = log_map(z0[None].expand_as(zt), zt).reshape(T, -1)
    cv = F.cosine_similarity(th, tr, dim=-1)
    ok = (tr.norm(dim=-1) > 1e-3).float()
    return float((torch.rad2deg(torch.acos(cv.clamp(-1, 1))) * ok).sum() / ok.sum().clamp_min(1))


def write(rows_, path):
    v = torch.cat([torch.cat(list(r), dim=3) for r in rows_], dim=2).permute(0, 2, 3, 1).contiguous().numpy()
    tmp = path + ".tmp.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{v.shape[2]}x{v.shape[1]}",
                    "-framerate", "8", "-i", "-", "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart", tmp],
                   input=v.tobytes(), check=True)
    os.replace(tmp, path)


def render(ck, out, seed=0, clips=None, per_strip=5, kind=None, tag="train"):
    os.chdir(REPO)
    t_start = time.time()
    dev = torch.device("cuda")
    torch.manual_seed(seed)
    kind = kind or detect(ck)
    ra = dict(ck["args"])
    T = int(ra.get("T", 32))
    step = int(ck["step"])
    LAT, FR = ra["latent_dir"], ra["frames_dir"]
    wins = json.load(open(OVERFIT))
    ids = list(range(len(wins)))[:clips] if clips else list(range(len(wins)))
    mm = {}

    def latents(w):
        if w["shard"] not in mm:
            path = osp.join(LAT, w["shard"], "latents.f16")
            mm[w["shard"]] = np.memmap(path, dtype=np.float16, mode="r", shape=(osp.getsize(path) // (256 * 384 * 2), 256, 384))
        return torch.from_numpy(np.array(mm[w["shard"]][w["offset"]:w["offset"] + T + 1])).float()

    net = build(kind, ck, dev)
    gen = make_generator(kind, ck, net, seed, dev)
    from halfsphere.backbone import SE2Backbone
    from halfsphere.metrics import HalfLPIPS
    bb = SE2Backbone.from_checkpoint(ra["dec_job"], ckpt_fname=ra["dec_ckpt"], dev_dir=ra["dec_dev_dir"], device=dev, compute_dtype=torch.bfloat16)
    bb.g.encoder = None
    bb.g.decoder.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in ck["dec"].items()}, strict=True)
    if ra.get("dec_sdpa", "keep") != "keep":
        for m in bb.g.decoder.modules():
            if hasattr(m, "sdpa_mode"):
                m.sdpa_mode = ra["dec_sdpa"]
    bb.g.requires_grad_(False).eval()
    lp = HalfLPIPS(dev)
    lp.fn.requires_grad_(False)
    dec = lambda z: torch.cat([bb.decode(z[i:i + 33], 0.0) for i in range(0, z.shape[0], 33)]).float().clamp(-1, 1)
    u8 = lambda x: ((x + 1) * 127.5).round().clamp(0, 255).to(torch.uint8).cpu()
    pix_move = lambda x: (x[1:T + 1] - x[:1]).abs().mean(dim=(1, 2, 3)) / 2
    os.makedirs(out, exist_ok=True)
    idx_path = osp.join(out, "index.json")
    idx = json.load(open(idx_path)) if osp.exists(idx_path) else {"renders": []}
    with torch.no_grad():
        for si in range(0, len(ids), per_strip):
            s = f"{tag}{si // per_strip + 1}"
            sids = ids[si:si + per_strip]
            ws = [wins[i] for i in sids]
            Z = torch.stack([latents(w) for w in ws]).to(dev)
            ZH = gen(Z[:, 0], sids)
            R, Tr, P, met = [], [], [], []
            for b, w in enumerate(ws):
                z, zh = Z[b], ZH[b]
                real = load_window(w["video_id"], w["f0"], range(T + 1), root=FR).to(dev).float() / 127.5 - 1
                x = dec(torch.cat([z[:1], zh]))
                xt = dec(z)
                lpp = float(lp.full(x[1:], real[1:]).mean())
                lpf = float(lp.full(x[:1].expand(T, -1, -1, -1), real[1:]).mean())
                lpt = float(lp.full(xt[1:], real[1:]).mean())
                mv = float(pix_move(x).sum() / pix_move(real).sum().clamp_min(1e-12))
                (txy, pxy), cap = sphere_map(z[0], [z[1:], zh])
                met.append({"true_xy": txy, "pred_xy": pxy, "map_captured": cap,
                            "true_deg": [round(float(v), 2) for v in geo_deg(z[:1].expand(T, -1, -1), z[1:])],
                            "pred_deg": [round(float(v), 2) for v in geo_deg(z[:1].expand(T, -1, -1), zh)],
                            "err_deg": [round(float(v), 2) for v in geo_deg(zh, z[1:])]})
                met[-1].update({"video_id": w["video_id"], "lpips": round(lpp, 4), "freeze_lpips": round(lpf, 4), "truth_lpips": round(lpt, 4),
                                "motion_ratio": round(mv, 3), "geo_err": round(float(geo_deg(zh, z[1:]).mean()), 2),
                                "dir_deg": round(dir_deg(z[0], z[1:], zh), 2), "clip": sids[b]})
                ru = u8(real)
                R.append(ru)
                Tr.append(torch.cat([ru[:1], u8(xt[1:])]))
                P.append(torch.cat([ru[:1], u8(x[1:])]))
            fn = f"ak_step{step:05d}_{s}.mp4"
            write([R, Tr, P], osp.join(out, fn))
            rec = {"step": step, "split": s, "file": f"media/{osp.basename(out.rstrip('/'))}/{fn}", "windows": met, "model": kind, "seed": seed,
                   "lpips": round(float(np.mean([m["lpips"] for m in met])), 4), "freeze_lpips": round(float(np.mean([m["freeze_lpips"] for m in met])), 4),
                   "truth_lpips": round(float(np.mean([m["truth_lpips"] for m in met])), 4), "motion_ratio": round(float(np.mean([m["motion_ratio"] for m in met])), 3),
                   "geo_err": round(float(np.mean([m["geo_err"] for m in met])), 2), "dir_deg": round(float(np.mean([m["dir_deg"] for m in met])), 2)}
            idx["renders"] = [r for r in idx["renders"] if not (r["step"] == step and r["split"] == s)] + [rec]
            print(json.dumps({k: rec[k] for k in ("step", "split", "model", "lpips", "freeze_lpips", "truth_lpips", "motion_ratio", "geo_err", "dir_deg")}), flush=True)
    idx["renders"].sort(key=lambda r: (r["step"], r["split"]))
    json.dump(idx, open(idx_path + ".tmp", "w"), indent=1)
    os.replace(idx_path + ".tmp", idx_path)
    print(json.dumps({"model": kind, "step": step, "seconds": round(time.time() - t_start, 1),
                      "peak_gb": round(torch.cuda.max_memory_allocated(dev) / 2**30, 2)}), flush=True)


def main():
    global OVERFIT
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--clips", type=int, default=0)
    p.add_argument("--windows", default=OVERFIT)
    a = p.parse_args()
    OVERFIT = a.windows
    out = osp.abspath(a.out)
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    render(ck, out, a.seed, a.clips or None)


if __name__ == "__main__":
    main()
