"""
SE3D sampling: the Sphere Encoder sampling loop, the realism score, and a sweep / generate / select tool.

Sampling loop (`generate`): draw an object latent on the sphere, decode it at angles[0]; then for every later angle
a: re-encode with the SE3D encoder, rotate a degrees toward fresh noise, decode at a. `clean=True` adds one more
encode -> decode at angle 0. With a caption embedding `c` and guidance w != 1, every decode uses classifier-free
guidance: null + w * (caption - null), put back on each view's sphere. Best setting: config "A" (85 deg x 4), w = 3.

Realism score (no ground truth): DINOv3 features (the frozen SE2 encoder, mean-pooled patch tokens) of views
0/90/180/270 deg, averaged -> cosine similarity to the NEAREST object of a bank of training objects. Calibration: the
same score for the 250 held-out test objects (SE2 re-drawn, so they are in the decoded-image domain). A sample is
"realistic" if its score >= the 10th percentile tau of the test objects and the object covers >= 2% of the image.

Command line (sweep the CONFIGS on --n_sweep seeds, generate --n_gen with the best one, keep the best --n_best):
    python -m se3d.routes.r5_se3d.sample --ckpt <ema ckpt> --split <split.json> --out <dir> [--gen_configs A]
Outputs in --out: sweep_XX.jpg (8 samples per config), best_XX.jpg (sample above its nearest training object),
random_XX.jpg, gen_select.json (all scores). Caption-conditioned scoring of a checkpoint: see scoreboard.py.

Usage (import):
    from se3d.routes.r5_se3d.sample import CONFIGS, config, generate
    angles, clean = config("A")
    lat = generate(model, seeds=[0, 1], angles=angles, clean=clean, K=12, c=caption_emb, w=3.0)   # [2, 12, 256, 384]
"""
import argparse
import json
import math
import os
import os.path as osp
import random

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from se3d.routes.r5_se3d.data import Objects, load_views
from se3d.routes.r5_se3d.model import load_se3d, sph

# name -> (angles, clean). The letter is the short name used on command lines ("cfg:A", --gen_configs A).
CONFIGS = {
    "A 85x4 (current)": ([85, 85, 85, 85], False),
    "B 85x8": ([85] * 8, False),
    "C 90 then 85x3": ([90, 85, 85, 85], False),
    "D 85 then 70x3": ([85, 70, 70, 70], False),
    "E 85 then 60x3": ([85, 60, 60, 60], False),
    "F 85 then 45x3": ([85, 45, 45, 45], False),
    "G anneal 85-75-60-45": ([85, 75, 60, 45], False),
    "H anneal 85..20 (8)": ([85, 80, 70, 60, 50, 40, 30, 20], False),
    "I anneal 85-75-60-45 + clean": ([85, 75, 60, 45], True),
    "J 85x4 + clean": ([85, 85, 85, 85], True),
    "K 85x1 + clean": ([85], True),
}
FV = [0, 3, 6, 9]  # feature views within the 12 (0, 90, 180, 270 deg)


def config_name(letter):
    """Short letter ("A") -> full CONFIGS key ("A 85x4 (current)")."""
    return next(k for k in CONFIGS if k.startswith(letter.strip() + " "))


def config(letter):
    """Short letter -> (angles, clean)."""
    return CONFIGS[config_name(letter)]


def guidance_schedule(w, n_decodes):
    """Guidance weight per decode: a number -> the same for all; a list -> per step, padded with its last value."""
    ws = list(w) if isinstance(w, (list, tuple)) else [w] * n_decodes
    return ws + [ws[-1]] * (n_decodes - len(ws))


@torch.no_grad()
def generate(m, seeds, angles, clean, K, rho=0.0, c=None, w=1.0):
    """Sample len(seeds) objects with the SE3D model m -> view latents [B, K, 256, 384] (float32).

    Each seed has its own random generator, so a sample depends only on its seed. angles / clean: a CONFIGS entry.
    c: caption embeddings [B, cond_dim] (None = unconditional); w: guidance weight (number or one per decode).
    rho > 0 (ablation, view-slot latents only): tied noise, each view slot = rho * shared noise + sqrt(1 - rho^2) * own.
    Runs on the device of m (bf16 autocast on CUDA, float32 on CPU)."""
    dev = next(m.parameters()).device
    gens = [torch.Generator(device=dev).manual_seed(int(s)) for s in seeds]

    def rnd():
        """Fresh noise for every sample from its own generator, put on the object sphere."""
        z = torch.stack([torch.randn(m.n_lat, m.C_lat, device=dev, generator=g) for g in gens])
        if rho > 0:
            sh = torch.stack([torch.randn(256, m.C_lat, device=dev, generator=g) for g in gens])
            z = rho * sh.repeat(1, m.n_lat // 256, 1) + math.sqrt(1 - rho ** 2) * z
        return sph(z)
    B = len(seeds)
    ws = guidance_schedule(w, len(angles) + 1)

    def dec(z, ang, w):  # classifier-free guidance: null + w * (caption - null), back on each view's sphere
        """One decode with classifier-free guidance w (plain conditional decode when w = 1 or no caption)."""
        if c is None or w == 1.0:
            return m.decode(z, ang, c).float()
        dc, du = m.decode(z, ang, c).float(), m.decode(z, ang, None).float()
        g = du + w * (dc - du)
        return sph(g.flatten(0, 1)).view_as(g)
    with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
        out = dec(rnd(), torch.full((B,), float(angles[0]), device=dev), ws[0])
        for i, a in enumerate(angles[1:], 1):
            t = math.radians(a); zz = m.encode(out).float()
            out = dec(math.cos(t) * zz + math.sin(t) * rnd(), torch.full((B,), float(a), device=dev), ws[i])
        if clean:
            out = dec(m.encode(out), torch.zeros(B, device=dev), ws[len(angles)])
    return out


@torch.no_grad()
def realism_features(se2, x01):
    """[N, V, 3, H, W] images in [0, 1] -> [N, 384] unit vectors: SE2 (DINOv3) patch tokens mean-pooled per view,
    normalised, averaged over the V views, normalised again."""
    N, V = x01.shape[:2]
    t = torch.cat([se2.encode_tokens(c * 2 - 1).mean(1) for c in x01.flatten(0, 1).split(48)])
    return F.normalize(F.normalize(t, dim=1).view(N, V, -1).mean(1), dim=1)


def fg_fraction(x01):
    """[..., V, 3, H, W] in [0, 1] -> share of non-white pixels (any channel < 0.97) per sample [...]."""
    return (x01.amin(-3) < 0.97).float().mean((-3, -2, -1))


def select_diverse(sims, nns, fgs, fts, n_best, min_fg=0.02, max_cos=0.97):
    """Greedy pick of up to n_best samples by descending realism score sims [N]: skip samples with foreground < min_fg,
    samples whose nearest training object nns [N] is already used, and near-duplicates (feature cosine > max_cos with
    a chosen sample; fts [N, D] unit vectors). Returns the chosen indices."""
    chosen, used_nn = [], set()
    for i in np.argsort(-np.asarray(sims)):
        if fgs[i] < min_fg or int(nns[i]) in used_nn:
            continue
        if chosen and (fts[i] @ fts[chosen].T).max().item() > max_cos:
            continue
        chosen.append(int(i)); used_nn.add(int(nns[i]))
        if len(chosen) == n_best:
            break
    return chosen


def strip(rows):
    """List of [K, 3, H, W] tensors in [0, 1] -> one PIL image: the K views of a row side by side, rows stacked."""
    s = torch.cat([torch.cat(list(r.cpu()), 2) for r in rows], 1)
    return Image.fromarray((s.clamp(0, 1).permute(1, 2, 0).numpy() * 255).round().astype(np.uint8))


def main(argv=None):
    """Sweep the sampling configs, generate many samples with the best one, select the most realistic and save images + scores."""
    p = argparse.ArgumentParser(description="SE3D sampling sweep + generation + automatic selection (see the module docstring).")
    p.add_argument("--ckpt", required=True, help="SE3D checkpoint (EMA weights are used)")
    p.add_argument("--split", required=True, help="split json {train, test}")
    p.add_argument("--out", required=True)
    p.add_argument("--bank", type=int, default=3000, help="training objects in the nearest-neighbour bank")
    p.add_argument("--n_sweep", type=int, default=64, help="seeds per config in the sweep")
    p.add_argument("--n_gen", type=int, default=500, help="samples per generation config")
    p.add_argument("--n_best", type=int, default=50)
    p.add_argument("--n_random", type=int, default=16)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--gen_configs", default="", help="comma list of config letters (e.g. F,E,I) to generate with; default = picked by the sweep")
    p.add_argument("--sweep_from", default="", help="reuse the sweep of an earlier gen_select.json (skips the sweep)")
    a = p.parse_args(argv)
    from se3d.se2.wrapper import SE2

    os.makedirs(a.out, exist_ok=True)
    m, ck = load_se3d(a.ckpt)
    views = ck["views"]; K = len(views)
    se2 = SE2("large-fdlite-256")
    dec = lambda zv: torch.cat([se2.to01(se2.decode(c, None, 0.0)) for c in zv.split(24)]).clamp(0, 1)
    feat = lambda x01: realism_features(se2, x01)

    S = json.load(open(a.split))
    random.seed(1)
    # realism bank: features of --bank training objects. A sample's score = cosine to its nearest bank object
    bank_dirs = sorted(random.sample(S["train"], a.bank))
    dl = torch.utils.data.DataLoader(Objects(bank_dirs, [views[i] for i in FV]), batch_size=32, num_workers=4)
    bank = torch.cat([feat(x.cuda()) for x in dl])  # [bank, 384]
    print("bank", bank.shape, flush=True)
    # calibration: the same score for the real test objects, re-drawn by SE2 so they look like decoded images.
    # why: tau (10th percentile) then means "as real as 90% of real objects"
    tl = torch.utils.data.DataLoader(Objects(S["test"], [views[i] for i in FV]), batch_size=16, num_workers=4)
    cal = []
    with torch.no_grad():
        for x in tl:
            x = x.cuda(); xs = dec(se2.encode(x.flatten(0, 1) * 2 - 1)).view_as(x)
            cal.append((feat(xs) @ bank.T).max(1).values)
    cal = torch.cat(cal).cpu().numpy()
    tau = float(np.percentile(cal, 10))
    print(f"calibration ({len(cal)} test objects): NN sim median {np.median(cal):.4f}, 10th pct tau {tau:.4f}", flush=True)

    @torch.no_grad()
    def run(seeds, angles, clean, keep_imgs=0):
        """Generate the given seeds in batches and score them: realism (nearest-bank cosine), nearest object, foreground, features."""
        sims, nns, fgs, fts, imgs = [], [], [], [], []
        for i in range(0, len(seeds), a.batch):
            sd = seeds[i:i + a.batch]
            out = generate(m, sd, angles, clean, K)
            x = dec(out.flatten(0, 1)).view(len(sd), K, 3, 256, 256)
            f = feat(x[:, FV]); s = f @ bank.T
            sims.append(s.max(1).values); nns.append(s.argmax(1)); fts.append(f)
            fgs.append(fg_fraction(x))
            if len(imgs) * a.batch < keep_imgs:
                imgs.append(x.cpu())
        sims, nns, fgs, fts = torch.cat(sims).cpu().numpy(), torch.cat(nns).cpu().numpy(), torch.cat(fgs).cpu().numpy(), torch.cat(fts)
        return sims, nns, fgs, fts, (torch.cat(imgs) if imgs else None)

    # 1) schedule sweep
    sweep = json.load(open(a.sweep_from))["sweep"] if a.sweep_from else {}
    seeds = list(range(a.n_sweep))
    for ci, (name, (angles, clean)) in enumerate(CONFIGS.items() if not a.sweep_from else []):
        sims, nns, fgs, fts, imgs = run(seeds, angles, clean, keep_imgs=8)
        real = (sims >= tau) & (fgs >= 0.02)
        g = fts @ fts.T; n = len(fts)
        div = float(1 - (g.sum() - g.diag().sum()).item() / (n * (n - 1)))
        sweep[name] = {"angles": angles, "clean": clean, "pct_realistic": float(real.mean() * 100), "mean_sim": float(sims.mean()),
                       "diversity": div, "unique_nn_pct": float(len(set(nns.tolist())) / n * 100), "empty_pct": float((fgs < 0.02).mean() * 100),
                       "img": f"sweep_{ci:02d}.jpg"}
        small = F.interpolate(imgs[:8].flatten(0, 1), size=128, mode="area").view(8, K, 3, 128, 128)
        strip(list(small)).save(osp.join(a.out, f"sweep_{ci:02d}.jpg"), quality=88)
        print("SWEEP", name, json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in sweep[name].items()}), flush=True)
    base_div = sweep["A 85x4 (current)"]["diversity"]
    ok = {k: v for k, v in sweep.items() if v["diversity"] >= 0.8 * base_div}  # do not trade away diversity
    best = max(ok, key=lambda k: (ok[k]["pct_realistic"], ok[k]["mean_sim"]))
    gcfg = [config_name(c) for c in a.gen_configs.split(",")] if a.gen_configs else [best]
    print("GEN_CONFIGS", gcfg, flush=True)

    # 2) generate many with the chosen schedule(s) and select
    parts = [run(list(range(1000 + ci * a.n_gen, 1000 + (ci + 1) * a.n_gen)), *CONFIGS[c]) for ci, c in enumerate(gcfg)]
    gseeds = [s for ci in range(len(gcfg)) for s in range(1000 + ci * a.n_gen, 1000 + (ci + 1) * a.n_gen)]
    gcfg_of = [c for c in gcfg for _ in range(a.n_gen)]
    sims, nns, fgs = (np.concatenate([q[j] for q in parts]) for j in range(3))
    fts = torch.cat([q[3] for q in parts])
    real = (sims >= tau) & (fgs >= 0.02)
    chosen = select_diverse(sims, nns, fgs, fts, a.n_best)
    rand = [i for i in range(len(gseeds)) if i not in set(chosen)][: a.n_random]
    recs = []
    for tag, idx in (("best", chosen), ("random", rand)):
        for k, i in enumerate(idx):
            out = generate(m, [gseeds[i]], *CONFIGS[gcfg_of[i]], K)
            rows = [dec(out[0])]
            if tag == "best":
                rows.append(load_views(bank_dirs[nns[i]], views).cuda())
            strip(rows).save(osp.join(a.out, f"{tag}_{k:02d}.jpg"), quality=90)
            recs.append({"set": tag, "rank": k + 1, "seed": gseeds[i], "sim": float(sims[i]), "fg": float(fgs[i]), "realistic": bool(real[i]),
                         "nn_obj": osp.basename(bank_dirs[nns[i]]), "config": gcfg_of[i], "img": f"{tag}_{k:02d}.jpg"})
    res = {"ckpt": a.ckpt, "step": ck.get("step"), "views": views, "tau": tau, "cal_median": float(np.median(cal)), "bank": a.bank,
           "sweep": sweep, "best_config": best, "gen_configs": gcfg, "gen": {"n": len(gseeds), "pct_realistic": float(real.mean() * 100),
           "pct_realistic_by_config": {c: float(real[[j for j, x in enumerate(gcfg_of) if x == c]].mean() * 100) for c in gcfg},
           "sims_pct": {q: float(np.percentile(sims, q)) for q in (10, 50, 90)}}, "samples": recs}
    json.dump(res, open(osp.join(a.out, "gen_select.json"), "w"), indent=1)
    print("GEN", json.dumps(res["gen"]), flush=True)
    print("SELECT_DONE", a.out)


if __name__ == "__main__":
    main()
