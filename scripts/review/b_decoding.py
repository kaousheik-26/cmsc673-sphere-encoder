"""Review B: SE2 decode-angle semantics + the FrameNet "ghost" on UCF-101 HorseRiding VAL (19 clips, window start 0, encoder z0).

Part 1 (decoded): every model's frames 1..32 (and decoded truth: encoder + searched latents) are decoded with the
fine-tuned SE2 decoder under variants
    c<a>  pass alpha=a to the decoder's angle conditioning, latent untouched         (= eval_frameflow "p0a<a>")
    n<a>  rotate the latent toward fresh spherified noise by a (SE2's training noising, sphere/model.py:331) AND pass a
    p1    per-token re-projection (zero mean / unit RMS over channels, then global f), alpha = 0  (= "p1a0")
  metrics vs the REAL frames 1..32: LPIPS (mean; best-of-n for FrameFlow), pixel flicker, FD-DINO (DINOv3 CLS,
  per-sample sets, same protocol as eval_frameflow --feat_fd), sharpness = Laplacian energy ratio vs real, motion ratio.
Part 2 (latent): per horizon k, angle(z0, z^_k) vs real; ensemble tangent shrinkage ||mean_m log(z^m)|| / mean_m ||log(z^m)||;
  single member vs ensemble; per-token statistics (channel mean, RMS, RMS spread, cosine to frame-0 token, token-projection
  gap) for encoder / searched / FrameNet / FrameFlow latents and for noised encoder latents (the decoder's training inputs at a);
  re-encode gap angle(encode(decode(z)), z) at alpha 0.
"""
import argparse
import json
import math
import os
import os.path as osp
import time

import numpy as np
import torch
import torch.nn.functional as Fn

from halfsphere.geometry import f as spherify, project_tokens, bnorm
from spherevideo.baselines import geo_deg
from spherevideo.framenet import FrameNet
from spherevideo.frameflow import FrameFlow
from spherevideo.predict import log_map
from spherevideo.ucf101 import LatentStore, read_clip

p = argparse.ArgumentParser()
p.add_argument("--out", default="_setup/ucf/paper/review/B_decoding_raw.json")
p.add_argument("--cache", default="workspace/ucf101_cache/fps8_imagenet256")
p.add_argument("--srch_cache", default="workspace/ucf101_cache/search_smooth")
p.add_argument("--root", default="workspace/datasets/ucf101")
p.add_argument("--ff", default="workspace/runs/ff/final/K_c4_1k.pt")
p.add_argument("--fnC", default="workspace/runs/ff/fnC/results.json:fnC_ens8")
p.add_argument("--ucf", default="workspace/runs/ucf_hr/eval_after_prune/results.json:mix1024_ens16")
p.add_argument("--clips", type=int, default=19)
p.add_argument("--samples", type=int, default=4)
p.add_argument("--steps", type=int, default=25)
p.add_argument("--alphas", type=float, nargs="+", default=[0, 5, 10, 20, 35, 50])
p.add_argument("--dec_job", default="sphere2-dinov3-vits16plus-pretrain-lvd1689m-base-imagenet-256px-ucf1")
p.add_argument("--dec_ckpt", default="ep0015.pth")
p.add_argument("--dec_dev_dir", default="workspace/decft")
p.add_argument("--noise_seed", type=int, default=1234)
args = p.parse_args()
T = 32
dev = torch.device("cuda")
torch.backends.cuda.matmul.allow_tf32 = True


# ---------------------------------------------------------------- models (copied from scripts/eval_frameflow.py)
def load_ff(path):
    ck = torch.load(path, map_location=dev, weights_only=False)
    a = ck["args"]
    ff = FrameFlow(ck["s_k"], patch=a["patch"], width=a["width"], depth=a["depth"], heads=a["heads"], noise_rho=a.get("noise_rho", 0.0), mode=a.get("model", "flow")).to(dev).eval()
    ff.load_state_dict({k: v.float() for k, v in ck["net"].items()})
    return ff


def ens_paths(spec):
    fp, key = spec.split(":")
    return [q.strip() for q in json.load(open(fp))[key]["ckpt"].split(":", 1)[1].split(",")]


class FrameNetEns(torch.nn.Module):
    def __init__(self, paths, latent_shape):
        super().__init__()
        nets = []
        for pth in paths:
            ck = torch.load(pth, map_location=dev, weights_only=False)
            a = ck["args"]
            n = FrameNet(token_dim=latent_shape[-1], n_tokens=latent_shape[-2], width=a["width"], depth=a["depth"],
                         heads=a["heads"], arch=a["arch"]).to(dev).eval()
            n.load_state_dict({k: v.float() for k, v in ck["net"].items()})
            nets.append(n)
        self.nets = torch.nn.ModuleList(nets)

    @torch.no_grad()
    def members(self, z0):  # [1,N,D] -> [M,T,N,D] (each member on the sphere)
        zz = z0.expand(T, *z0.shape[1:])
        t = torch.arange(1, T + 1, device=z0.device).float() / T
        return torch.stack([n(zz, t).float() for n in self.nets])

    @staticmethod
    def combine(m):  # eval_frameflow FrameNetEns.clip: spherify(mean of members)
        return spherify(m.mean(0))


# ---------------------------------------------------------------- helpers
def frechet(a, b):
    from scipy import linalg
    mu1, mu2 = a.mean(0), b.mean(0)
    s1, s2 = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    cs, _ = linalg.sqrtm(s1 @ s2, disp=False)
    return float(((mu1 - mu2) ** 2).sum() + np.trace(s1 + s2 - 2 * cs.real))


LAPK = torch.tensor([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=torch.float32, device=dev).view(1, 1, 3, 3)


def lap_energy(x):  # [F,3,H,W] in [-1,1] -> [F]
    g = ((x + 1) / 2 * torch.tensor([0.299, 0.587, 0.114], device=dev).view(1, 3, 1, 1)).sum(1, keepdim=True)
    return Fn.conv2d(g, LAPK).square().mean(dim=(1, 2, 3))


HB = torch.linspace(0, 2, 401, device=dev)


class TokAcc:
    """Per-token latent statistics accumulated over clips. z [F,N,D] (global-sphere scale: mean square 1), ref0 [N,D]."""

    def __init__(self):
        self.s = {}
        self.cos_k = torch.zeros(T, device=dev, dtype=torch.float64)
        self.rstd_k = torch.zeros(T, device=dev, dtype=torch.float64)
        self.hist = torch.zeros(400, device=dev, dtype=torch.float64)
        self.n = 0
        self.nk = 0

    def add(self, z, ref0):
        z = z.float()
        mu = z.mean(-1)
        r = z.square().mean(-1).sqrt()
        cos = Fn.cosine_similarity(z, ref0[None].float(), dim=-1)
        gap = bnorm(z - project_tokens(z)) / bnorm(z)
        vals = {"tok_mean_abs": mu.abs().mean(), "tok_mean_rms": mu.square().mean().sqrt(), "tok_rms_mean": r.mean(),
                "tok_rms_std_over_tokens": r.std(dim=1).mean(), "tok_rms_min": r.min(dim=1).values.mean(),
                "tok_rms_max": r.max(dim=1).values.mean(), "cos_to_frame0_token": cos.mean(),
                "token_proj_gap": gap.mean()}
        for k, v in vals.items():
            self.s[k] = self.s.get(k, 0.0) + float(v)
        self.n += 1
        if z.shape[0] == T:
            self.cos_k += cos.mean(1).double()
            self.rstd_k += r.std(dim=1).double()
            self.nk += 1
        self.hist += torch.histc(r.flatten(), 400, 0, 2).double()

    def result(self):
        out = {k: v / self.n for k, v in self.s.items()}
        c = self.hist.cumsum(0) / self.hist.sum()
        for q in (0.01, 0.05, 0.5, 0.95, 0.99):
            out[f"tok_rms_q{int(q * 100):02d}"] = float(HB[1:][int((c < q).sum().clamp(max=399))])
        out["tok_rms_frac_lt_0.9"] = float(c[int(0.9 / 2 * 400) - 1])
        out["tok_rms_frac_gt_1.1"] = float(1 - c[int(1.1 / 2 * 400) - 1])
        if self.nk:
            out["cos_to_frame0_token_k"] = [round(float(v) / self.nk, 4) for v in self.cos_k]
            out["tok_rms_std_k"] = [round(float(v) / self.nk, 4) for v in self.rstd_k]
        return out


# ---------------------------------------------------------------- main
@torch.no_grad()
def main():
    t_start = time.time()
    enc = LatentStore(args.cache, ["HorseRiding"], args.root, device=dev)
    srch = LatentStore(args.srch_cache, ["HorseRiding"], args.root, device=dev)
    assert enc.Z.shape == srch.Z.shape and torch.equal(enc.rows, srch.rows)
    L = math.prod(enc.latent_shape)
    from halfsphere.backbone import SE2Backbone
    from halfsphere.metrics import HalfLPIPS
    bb = SE2Backbone.from_checkpoint(args.dec_job, ckpt_fname=args.dec_ckpt, dev_dir=args.dec_dev_dir, device=dev, compute_dtype=torch.bfloat16)
    print("decoder", bb.ckpt_path, "angle_conditioned", bb.angle_conditioned, "max_angle", bb.max_angle_deg, flush=True)
    lp = HalfLPIPS(dev)
    from transformers import AutoModel
    dino = AutoModel.from_pretrained("facebook/dinov3-vits16plus-pretrain-lvd1689m", local_files_only=True).to(dev).eval()
    mu_in = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    sd_in = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)

    def dfeat(x):
        x = Fn.interpolate((x + 1) / 2, size=224, mode="bicubic", align_corners=False).clamp(0, 1)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return dino(pixel_values=(x - mu_in) / sd_in).last_hidden_state[:, 0].float().cpu().numpy()

    ff = load_ff(args.ff)
    ens = {"fnC": FrameNetEns(ens_paths(args.fnC), enc.latent_shape), "ucf": FrameNetEns(ens_paths(args.ucf), enc.latent_shape)}
    ens_names = {"fnC": ("fnC_ens8", "fnC_s0"), "ucf": ("ucf_ens16", "ucf_s0")}
    s0_idx = {k: [i for i, q in enumerate(ens_paths(s)) if "_s0/" in q or "/s0/" in q][0] for k, s in (("fnC", args.fnC), ("ucf", args.ucf))}
    print("seed-0 member index", s0_idx, flush=True)

    rows = [r for r in enc.views("val", False).tolist() if r[1] >= T + 1]
    rows = rows[:: max(1, len(rows) // args.clips)][: args.clips]
    A = args.alphas
    variants = [f"c{a:g}" for a in A] + [f"n{a:g}" for a in A if a > 0] + ["p1"]
    methods = ["truth_enc", "truth_srch", "ff_K_c4", "fnC_ens8", "fnC_s0", "ucf_ens16", "ucf_s0"]
    nsamp = {m: (args.samples if m.startswith("ff") else 1) for m in methods}
    D = {m: {v: {"lp_k": np.zeros(T), "lp_clip": [], "best_clip": [], "flick": [], "lap": [], "move": []} for v in variants} for m in methods}
    FE = {m: {v: [[] for _ in range(nsamp[m])] for v in variants} for m in methods}
    FE_real = []
    real_flick, real_move = [], []
    # latent accumulators
    lat_k = {k: np.zeros(T) for k in ["real_enc", "real_srch_vs_encz0", "fnC_ens8", "fnC_s0", "fnC_member_mean", "ucf_ens16", "ucf_s0",
                                      "ucf_member_mean", "ff_K_c4"]}
    shrink_k = {k: np.zeros(T) for k in ["fnC_tangent", "fnC_point", "ucf_tangent", "ucf_point", "ff_tangent_4samples"]}
    err_k = {k: np.zeros(T) for k in ["fnC_ens8", "fnC_s0", "ucf_ens16", "ucf_s0", "ff_K_c4", "freeze"]}
    tok = {k: TokAcc() for k in ["real_enc", "real_srch", "real_srch_vs_encz0", "fnC_ens8", "fnC_s0", "ucf_ens16", "ucf_s0", "ff_K_c4"]
           + [f"noised_enc_a{a:g}" for a in A if a > 0] + ["fnC_ens8_p1"]}
    reenc = {m: [] for m in methods}

    def dec(z, v, e):  # z [F,N,D] on the sphere; e [F,N,D] spherified noise
        a = float(v[1:]) if v[0] in "cn" else 0.0
        if v == "p1":
            z = spherify(project_tokens(z))
        elif v[0] == "n" and a > 0:
            r = math.radians(a)
            z = math.cos(r) * z + math.sin(r) * e  # sphere/model.py:331 (training) == SphereBackbone.rotate / model.spherify
        return bb.decode(z, a).float().clamp(-1, 1)

    for ci, (st, ln, _, cid, *_) in enumerate(rows):
        tc = time.time()
        rel = enc.meta[cid]["rel"]
        real = (read_clip(osp.join(args.root, "UCF-101", rel), enc.fps, bb.image_size, T + 1).float() / 127.5 - 1).to(dev)
        real_flick.append(float((real[1:] - real[:-1]).abs().mean() / 2))
        rm = (real[1:T + 1] - real[:1]).abs().mean(dim=(1, 2, 3)) / 2
        real_move.append(rm.cpu().numpy())
        lap_real = lap_energy(real[1:T + 1])
        FE_real.append(dfeat(real[1:T + 1]))
        z0 = enc.Z[st].float()[None]
        ze = enc.Z[st:st + T + 1].float()
        zs = srch.Z[st:st + T + 1].float()
        seqs = {"truth_enc": [ze], "truth_srch": [zs]}
        zk_real = ze[1:]
        # ---- FrameNet ensembles + seed-0 members
        for k, E in ens.items():
            mem = E.members(z0)  # [M,T,N,D]
            en = E.combine(mem)
            n_ens, n_s0 = ens_names[k]
            seqs[n_ens] = [torch.cat([z0, en])]
            seqs[n_s0] = [torch.cat([z0, mem[s0_idx[k]]])]
            zz = z0.expand(T, *z0.shape[1:])
            lat_k[n_ens] += geo_deg(zz, en).cpu().numpy()
            lat_k[n_s0] += geo_deg(zz, mem[s0_idx[k]]).cpu().numpy()
            lat_k[f"{k}_member_mean"] += torch.stack([geo_deg(zz, m) for m in mem]).mean(0).cpu().numpy()
            logs = torch.stack([log_map(zz, m) for m in mem])  # [M,T,N,D]
            num = bnorm(logs.mean(0))
            den = torch.stack([bnorm(l) for l in logs]).mean(0)
            shrink_k[f"{k}_tangent"] += (num / den).cpu().numpy()
            shrink_k[f"{k}_point"] += (bnorm(mem.mean(0)) / math.sqrt(L)).cpu().numpy()
            err_k[n_ens] += geo_deg(en, zk_real).cpu().numpy()
            err_k[n_s0] += geo_deg(mem[s0_idx[k]], zk_real).cpu().numpy()
            del mem, logs
        err_k["freeze"] += geo_deg(z0.expand(T, *z0.shape[1:]), zk_real).cpu().numpy()
        # ---- FrameFlow K_c4 (eval_frameflow decoded_eval sampling: seeds 500 + j, Euler 25, guidance 1, temp 1)
        fs = []
        for j in range(args.samples):
            g = torch.Generator(device=dev).manual_seed(500 + j)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                zh = ff.rollout(z0, T, steps=args.steps, sigma=0.0, guidance=1.0, generator=g, temp=1.0, method="euler").float()
            fs.append(zh[0])
        seqs["ff_K_c4"] = [torch.cat([z0, x]) for x in fs]
        zz = z0.expand(T, *z0.shape[1:])
        lat_k["ff_K_c4"] += np.mean([geo_deg(zz, x).cpu().numpy() for x in fs], 0)
        err_k["ff_K_c4"] += np.mean([geo_deg(x, zk_real).cpu().numpy() for x in fs], 0)
        logs = torch.stack([log_map(zz, x) for x in fs])
        shrink_k["ff_tangent_4samples"] += (bnorm(logs.mean(0)) / torch.stack([bnorm(l) for l in logs]).mean(0)).cpu().numpy()
        lat_k["real_enc"] += geo_deg(zz, zk_real).cpu().numpy()
        lat_k["real_srch_vs_encz0"] += geo_deg(zz, zs[1:]).cpu().numpy()
        # ---- token statistics
        tok["real_enc"].add(ze[1:], ze[0])
        tok["real_srch"].add(zs[1:], zs[0])
        tok["real_srch_vs_encz0"].add(zs[1:], ze[0])
        for m in ["fnC_ens8", "fnC_s0", "ucf_ens16", "ucf_s0"]:
            tok[m].add(seqs[m][0][1:], ze[0])
        tok["fnC_ens8_p1"].add(spherify(project_tokens(seqs["fnC_ens8"][0][1:])), ze[0])
        for x in fs:
            tok["ff_K_c4"].add(x, ze[0])
        # paired noise (same for every method / alpha within a clip)
        gN = torch.Generator(device=dev).manual_seed(args.noise_seed + ci)
        e = spherify(torch.randn((T + 1, *enc.latent_shape), device=dev, generator=gN))
        for a in A:
            if a > 0:
                r = math.radians(a)
                tok[f"noised_enc_a{a:g}"].add(math.cos(r) * ze[1:] + math.sin(r) * e[1:], ze[0])
        # ---- decode
        for m, ss in seqs.items():
            for v in variants:
                xs = [dec(z, v, e) for z in ss]
                Lp = torch.stack([lp.full(x[1:T + 1], real[1:T + 1]) for x in xs])  # [n,T]
                d = D[m][v]
                d["lp_k"] += Lp.mean(0).cpu().numpy()
                d["lp_clip"].append(float(Lp.mean()))
                d["best_clip"].append(float(Lp.mean(1).min()))
                d["flick"].append(float(np.mean([float((x[1:] - x[:-1]).abs().mean() / 2) for x in xs])))
                d["lap"].append(float(np.mean([float(lap_energy(x[1:T + 1]).mean() / lap_real.mean()) for x in xs])))
                d["move"].append(np.mean([((x[1:T + 1] - x[:1]).abs().mean(dim=(1, 2, 3)) / 2).cpu().numpy() for x in xs], 0))
                for j, x in enumerate(xs):
                    FE[m][v][j].append(dfeat(x[1:T + 1]))
                if v == "c0":  # re-encode gap: angle(encode(decode(z)), z), frames 1..32
                    reenc[m].append(float(np.mean([geo_deg(torch.cat([bb.encode(x[i:i + 33]) for i in range(1, T + 1, 33)]), z[1:]).mean().item() for x, z in zip(xs, ss)])))
        print(f"clip {ci + 1}/{len(rows)} {osp.basename(rel)} {time.time() - tc:.0f}s (total {time.time() - t_start:.0f}s)", flush=True)

    n = len(rows)
    rmv = np.stack(real_move).sum(0)
    R = np.concatenate(FE_real)
    out = {"clips": n, "clip_names": [osp.basename(enc.meta[r[3]]["rel"])[:-4] for r in rows], "samples_ff": args.samples,
           "decoder": bb.ckpt_path, "alphas": A, "variants": variants, "real_pix_flicker": float(np.mean(real_flick)),
           "fd_dino_real_halves": frechet(np.concatenate(FE_real[0::2]), np.concatenate(FE_real[1::2])), "frames_per_set": int(R.shape[0])}
    dd = {}
    for m in methods:
        dd[m] = {}
        for v in variants:
            d = D[m][v]
            fd = float(np.mean([frechet(np.concatenate(s), R) for s in FE[m][v]]))
            dd[m][v] = {"lpips": float(np.mean(d["lp_clip"])), "lpips_best": float(np.mean(d["best_clip"])), "best_of": nsamp[m],
                        "pix_flicker": float(np.mean(d["flick"])), "lap_ratio": float(np.mean(d["lap"])), "fd_dino": fd,
                        "pix_move_ratio": float(np.stack(d["move"]).sum() / rmv.sum()),
                        "lpips_k": [round(float(x) / n, 4) for x in d["lp_k"]], "lpips_clip": [round(x, 5) for x in d["lp_clip"]],
                        "best_clip": [round(x, 5) for x in d["best_clip"]]}
        dd[m]["reencode_gap_deg_c0"] = float(np.mean(reenc[m]))
    out["decoded"] = dd
    out["latent"] = {"angle_from_z0_k": {k: [round(float(x) / n, 3) for x in v] for k, v in lat_k.items()},
                     "angle_from_z0_mean": {k: float(v.mean() / n) for k, v in lat_k.items()},
                     "geo_err_vs_real_k": {k: [round(float(x) / n, 3) for x in v] for k, v in err_k.items()},
                     "geo_err_vs_real_mean": {k: float(v.mean() / n) for k, v in err_k.items()},
                     "shrink_k": {k: [round(float(x) / n, 4) for x in v] for k, v in shrink_k.items()},
                     "shrink_mean": {k: float(v.mean() / n) for k, v in shrink_k.items()},
                     "token_stats": {k: a.result() for k, a in tok.items()}}
    out["runtime_s"] = time.time() - t_start
    os.makedirs(osp.dirname(args.out), exist_ok=True)
    json.dump(out, open(args.out, "w"), indent=1)
    for m in methods:
        for v in variants:
            r = dd[m][v]
            print(f"{m:11s} {v:4s} lpips {r['lpips']:.4f} best{r['best_of']} {r['lpips_best']:.4f} flick {r['pix_flicker']:.4f} "
                  f"lap {r['lap_ratio']:.3f} fd {r['fd_dino']:.1f} move {r['pix_move_ratio']:.3f}", flush=True)
    print("done", time.time() - t_start, flush=True)


if __name__ == "__main__":
    main()
