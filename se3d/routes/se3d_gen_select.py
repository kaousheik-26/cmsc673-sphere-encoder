"""
SE3D generation: sampling-schedule sweep + generate many + automatic selection of the most realistic samples.
Realism score (no GT): DINOv3 patch features (the frozen SE2 encoder, mean-pooled) of 4 views (0/90/180/270 deg), averaged
-> cosine similarity to the NEAREST real training object in a bank of --bank training objects. Calibration: the same score
for the 250 held-out test objects (SE2 re-drawn, to match the decoded-image domain); a sample is "realistic" if its score
>= the 10th percentile of the test objects, and its object covers >= 2% of the image.
Schedules: angles[0] = angle given to D3 for the first decode of pure noise; each later angle a = re-encode with E3,
turn a degrees toward fresh noise, decode at a. clean = one more E3 -> D3 at angle 0 at the end.
  python -m se3d.routes.se3d_gen_select --ckpt <ema ckpt> --split <split.json> --out <dir>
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

from se3d.routes.r5_sphere3d import Objects, Sphere3D, load_views, sph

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


@torch.no_grad()
def generate(m, seeds, angles, clean, K, rho=0.0, c=None, w=1.0):
    """rho > 0 (view-slot latents only): tied noise - each view slot's noise = rho * one shared slot noise + sqrt(1 - rho^2) *
    its own noise (real objects' slot latents have cosine ~0.4 with each other; independent noise has 0)."""
    gens = [torch.Generator(device="cuda").manual_seed(int(s)) for s in seeds]

    def rnd():
        z = torch.stack([torch.randn(m.n_lat, m.C_lat, device="cuda", generator=g) for g in gens])
        if rho > 0:
            sh = torch.stack([torch.randn(256, m.C_lat, device="cuda", generator=g) for g in gens])
            z = rho * sh.repeat(1, m.n_lat // 256, 1) + math.sqrt(1 - rho ** 2) * z
        return sph(z)
    B = len(seeds)
    ws = list(w) if isinstance(w, (list, tuple)) else [w] * (len(angles) + 1)  # guidance per decode step (schedule)
    ws += [ws[-1]] * (len(angles) + 1 - len(ws))

    def dec(z, ang, w):  # classifier-free guidance: null + w * (caption - null), back on each view's sphere
        if c is None or w == 1.0:
            return m.decode(z, ang, c).float()
        dc, du = m.decode(z, ang, c).float(), m.decode(z, ang, None).float()
        g = du + w * (dc - du)
        return sph(g.flatten(0, 1)).view_as(g)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = dec(rnd(), torch.full((B,), float(angles[0]), device="cuda"), ws[0])
        for i, a in enumerate(angles[1:], 1):
            t = math.radians(a); zz = m.encode(out).float()
            out = dec(math.cos(t) * zz + math.sin(t) * rnd(), torch.full((B,), float(a), device="cuda"), ws[i])
        if clean:
            out = dec(m.encode(out), torch.zeros(B, device="cuda"), ws[len(angles)])
    return out  # [B, K, 256, 384]


def strip(rows):  # list of [K,3,H,W] in [0,1] -> uint8 image, rows stacked
    s = torch.cat([torch.cat(list(r.cpu()), 2) for r in rows], 1)
    return Image.fromarray((s.clamp(0, 1).permute(1, 2, 0).numpy() * 255).round().astype(np.uint8))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--split", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--bank", type=int, default=3000)
    p.add_argument("--n_sweep", type=int, default=64)
    p.add_argument("--n_gen", type=int, default=500)
    p.add_argument("--n_best", type=int, default=50)
    p.add_argument("--n_random", type=int, default=16)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--gen_configs", default="", help="comma list of config letters (e.g. F,E,I) to generate with; default = picked by the sweep")
    p.add_argument("--sweep_from", default="", help="reuse the sweep of an earlier gen_select.json (skips the sweep)")
    a = p.parse_args()
    from se3d.se2.wrapper import SE2

    os.makedirs(a.out, exist_ok=True)
    ck = torch.load(a.ckpt, map_location="cuda", weights_only=False)
    views = ck["views"]; K = len(views)
    from se3d.routes.r5_sphere3d import load_se3d
    m, _ = load_se3d(a.ckpt)
    se2 = SE2("large-fdlite-256")
    dec = lambda zv: torch.cat([se2.to01(se2.decode(c, None, 0.0)) for c in zv.split(24)]).clamp(0, 1)

    @torch.no_grad()
    def feat(x01):  # [N, V, 3, H, W] in [0,1] -> [N, 384] unit vectors
        N, V = x01.shape[:2]
        t = torch.cat([se2.encode_tokens(c * 2 - 1).mean(1) for c in x01.flatten(0, 1).split(48)])
        return F.normalize(F.normalize(t, dim=1).view(N, V, -1).mean(1), dim=1)

    S = json.load(open(a.split))
    random.seed(1)
    bank_dirs = sorted(random.sample(S["train"], a.bank))
    dl = torch.utils.data.DataLoader(Objects(bank_dirs, [views[i] for i in FV]), batch_size=32, num_workers=4)
    bank = torch.cat([feat(x.cuda()) for x in dl])  # [bank, 384]
    print("bank", bank.shape, flush=True)
    tl = torch.utils.data.DataLoader(Objects(S["test"], [views[i] for i in FV]), batch_size=16, num_workers=4)
    cal = []
    with torch.no_grad():
        for x in tl:
            x = x.cuda(); xs = dec(se2.encode(x.flatten(0, 1) * 2 - 1)).view_as(x)
            cal.append((feat(xs) @ bank.T).max(1).values)
    cal = torch.cat(cal).cpu().numpy()
    tau = float(np.percentile(cal, 10))
    print(f"calibration (250 test objects): NN sim median {np.median(cal):.4f}, 10th pct tau {tau:.4f}", flush=True)

    @torch.no_grad()
    def run(seeds, angles, clean, keep_imgs=0):
        sims, nns, fgs, fts, imgs = [], [], [], [], []
        for i in range(0, len(seeds), a.batch):
            sd = seeds[i:i + a.batch]
            out = generate(m, sd, angles, clean, K)
            x = dec(out.flatten(0, 1)).view(len(sd), K, 3, 256, 256)
            f = feat(x[:, FV]); s = f @ bank.T
            sims.append(s.max(1).values); nns.append(s.argmax(1)); fts.append(f)
            fgs.append((x.amin(2) < 0.97).float().mean((1, 2, 3)))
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
    ok = {k: v for k, v in sweep.items() if v["diversity"] >= 0.8 * base_div}
    best = max(ok, key=lambda k: (ok[k]["pct_realistic"], ok[k]["mean_sim"]))
    gcfg = [next(k for k in CONFIGS if k.startswith(c.strip() + " ")) for c in a.gen_configs.split(",")] if a.gen_configs else [best]
    print("GEN_CONFIGS", gcfg, flush=True)

    # 2) generate many with the best schedule and select
    parts = [run(list(range(1000 + ci * a.n_gen, 1000 + (ci + 1) * a.n_gen)), *CONFIGS[c]) for ci, c in enumerate(gcfg)]
    gseeds = [s for ci in range(len(gcfg)) for s in range(1000 + ci * a.n_gen, 1000 + (ci + 1) * a.n_gen)]
    gcfg_of = [c for c in gcfg for _ in range(a.n_gen)]
    sims, nns, fgs = (np.concatenate([q[j] for q in parts]) for j in range(3))
    fts = torch.cat([q[3] for q in parts])
    real = (sims >= tau) & (fgs >= 0.02)
    order = np.argsort(-sims)
    chosen, used_nn = [], set()
    for i in order:
        if fgs[i] < 0.02 or nns[i] in used_nn:
            continue
        if chosen and (fts[i] @ fts[chosen].T).max().item() > 0.97:  # near-duplicate of a chosen sample
            continue
        chosen.append(int(i)); used_nn.add(int(nns[i]))
        if len(chosen) == a.n_best:
            break
    rand = [i for i in range(len(gseeds)) if i not in set(chosen)][: a.n_random]
    recs = []
    for tag, idx in (("best", chosen), ("random", rand)):
        for k, i in enumerate(idx):
            out = generate(m, [gseeds[i]], *CONFIGS[gcfg_of[i]], K)
            x = dec(out[0])
            rows = [x]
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
