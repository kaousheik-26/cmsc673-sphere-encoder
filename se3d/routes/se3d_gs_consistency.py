"""
Multi-view consistency of 12-view object sets via a per-object 3D Gaussian Splatting fit (gsplat, se3d/gs/fit_gsplat.py;
init = visual hull of the views, sh degree 0, white background):
  held-out test : fit GS on 8 ring views, render the 4 held-out views (60/150/240/330 deg) and score them against the
                  held-out images (PSNR / SSIM / LPIPS). One consistent 3D object -> high scores.
  full fit      : fit GS on all 12 views; how well ONE 3D model explains all of them. Orbit videos (ring height and +25 deg).
Sources (same protocol for each):
  gt          real G-Objaverse views of test objects, their true cameras            (reference: real = consistent)
  gt_canon    the same real views with the canonical camera (elev 0, radius 1.735)  (cost of not knowing the camera)
  recon       SE3D encode -> decode of those real views, true cameras
  gen_best    the best-50 SE3D generations of gen_select.json, canonical camera
  gen_random  50 random SE3D generations from the same 1,500 pool, canonical camera
  python -m se3d.routes.se3d_gs_consistency --source gt --out <dir> [--n 50 --iters 2000 --videos 8]
"""
import argparse
import json
import math
import os
import os.path as osp
import random
import time

import numpy as np
import torch
from PIL import Image

from se3d.eval.gs_video import visual_hull_points, write_panels
from se3d.eval.metrics import lpips, psnr, ssim
from se3d.geometry.cameras import orbit_w2c
from se3d.gs.fit_gsplat import fit_gs, render_gs
from se3d.routes.r5_sphere3d import Sphere3D, load_views

VIEWS = list(range(27, 39))  # G-Objaverse low ring, view 27 = azimuth 0, 30 deg apart
TR, TE = [0, 1, 3, 4, 6, 7, 9, 10], [2, 5, 8, 11]  # held-out azimuths 60 / 150 / 240 / 330
K_ = [[355.5336866658778, 0.0, 128.0], [0.0, 355.5336866658778, 128.0], [0.0, 0.0, 1.0]]
CANON = (0.0, 1.735)  # median low-ring elevation / radius over 1,000 training objects


def true_cams(d):
    F = {f["view"]: f for f in json.load(open(osp.join(d, "cameras.json")))["frames"]}
    W = np.stack([np.array(F[v]["w2c"]) for v in VIEWS])
    c = -W[0, :3, :3].T @ W[0, :3, 3]; r = float(np.linalg.norm(c))
    return W, math.degrees(math.asin(c[2] / r)), r


def canon_cams():
    return np.stack([orbit_w2c(30.0 * k, CANON[0], CANON[1]) for k in range(12)]), CANON[0], CANON[1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", required=True, choices=["gt", "gt_canon", "recon", "gen_best", "gen_random"])
    p.add_argument("--out", required=True)
    p.add_argument("--n", type=int, default=50)
    p.add_argument("--iters", type=int, default=2000)
    p.add_argument("--videos", type=int, default=8)
    p.add_argument("--split", default="/fs/nexus-scratch/vinayakg/se3d/data/r5_split_250.json")
    p.add_argument("--ckpt", default="/fs/nexus-scratch/vinayakg/se3d/ckpt/se3d_obj10k_step100000_ema.pt")
    p.add_argument("--gensel", default="/fs/nexus-scratch/vinayakg/se3d/results/r5_sphere3d/se3d_genselect_step100000/gen_select.json")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    K = torch.tensor(K_, dtype=torch.float32, device="cuda")

    # objects
    if a.source.startswith("gen"):
        G = json.load(open(a.gensel)); n_gen = G["gen"]["n"] // len(G["gen_configs"])
        best = [r for r in G["samples"] if r["set"] == "best"]
        if a.source == "gen_best":
            items = [(f"seed{r['seed']}", r["seed"], r["config"]) for r in best][: a.n]
        else:
            pool = [s for s in range(1000, 1000 + G["gen"]["n"]) if s not in {r["seed"] for r in best}]
            random.seed(0)
            items = [(f"seed{s}", s, G["gen_configs"][(s - 1000) // n_gen]) for s in sorted(random.sample(pool, a.n))]
    else:
        S = json.load(open(a.split)); random.seed(0)
        items = [(osp.basename(d), d, None) for d in sorted(random.sample(S["test"], a.n))]

    se2 = m = None
    if a.source in ("recon", "gen_best", "gen_random"):
        from se3d.routes.se3d_gen_select import CONFIGS, generate
        from se3d.se2.wrapper import SE2
        se2 = SE2("large-fdlite-256")
        ck = torch.load(a.ckpt, map_location="cuda", weights_only=False)
        assert ck["views"] == VIEWS
        m = Sphere3D(K=12, attn="alt").cuda().eval(); m.load_state_dict(ck["ema"])
        dec = lambda zv: torch.cat([se2.to01(se2.decode(c, None, 0.0)) for c in zv.split(12)]).clamp(0, 1)

    def render(gs, W):
        return torch.cat([render_gs(gs, W[i:i + 12], K, 256, 256)[0] for i in range(0, len(W), 12)]).permute(0, 3, 1, 2).clamp(0, 1)

    def fit(x, W, idx):
        xh = x[idx].permute(0, 2, 3, 1).contiguous()
        xyz, col = visual_hull_points(xh, W[idx], K)
        hull = int(xyz.shape[0])
        if hull < 500:  # empty hull (views disagree on the silhouette): start from a random ball instead
            xyz = (torch.rand(20000, 3, device="cuda") * 2 - 1) * 0.45; col = torch.full_like(xyz, 0.5)
        return fit_gs(xh, W[idx], K, xyz, col, iters=a.iters, sh_degree=0), hull

    recs, t0 = [], time.time()
    for k, (name, src, cfg) in enumerate(items):
        torch.manual_seed(0)
        with torch.no_grad():
            if a.source.startswith("gen"):
                x = dec(generate(m, [src], *CONFIGS[cfg], 12)[0])
                Wn, el, rad = canon_cams()
            else:
                x = load_views(src, VIEWS).cuda()
                Wn, el, rad = canon_cams() if a.source == "gt_canon" else true_cams(src)
                if a.source == "recon":
                    zt = se2.encode(x * 2 - 1).float()
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        x = dec(m.decode(m.encode(zt[None]), torch.zeros(1, device="cuda")).float()[0])
        W = torch.tensor(Wn, dtype=torch.float32, device="cuda")
        g8, hull8 = fit(x, W, TR)
        g12, hull12 = fit(x, W, list(range(12)))
        with torch.no_grad():
            r8, r12 = render(g8, W), render(g12, W)
            rec = {"name": name, "config": cfg, "elev": el, "radius": rad, "hull8": hull8, "hull12": hull12, "n_gauss12": g12.n,
                   "heldout_psnr": psnr(r8[TE], x[TE]).mean().item(), "heldout_ssim": ssim(r8[TE], x[TE]).mean().item(),
                   "heldout_lpips": lpips(r8[TE], x[TE]).mean().item(), "train8_psnr": psnr(r8[TR], x[TR]).mean().item(),
                   "full12_psnr": psnr(r12, x).mean().item(), "full12_lpips": lpips(r12, x).mean().item()}
            rows = torch.cat([torch.cat(list(t), 2) for t in (x, r8, r12)], 1)
            Image.fromarray((rows.permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)).save(osp.join(a.out, f"{k:02d}_strip.jpg"), quality=88)
            if k < a.videos:
                azs = np.arange(0, 360, 7.5)
                ring = render(g12, torch.tensor(np.stack([orbit_w2c(az, el, rad) for az in azs]), dtype=torch.float32, device="cuda"))
                high = render(g12, torch.tensor(np.stack([orbit_w2c(az, el + 25, rad) for az in azs]), dtype=torch.float32, device="cuda"))
                inp = x[[int(round(az / 30)) % 12 for az in azs]]
                write_panels(osp.join(a.out, f"{k:02d}_orbit.mp4"), [("input view (nearest)", inp), ("GS, ring height", ring), ("GS, 25 deg higher (unseen)", high)], fps=12)
                rec["video"] = f"{k:02d}_orbit.mp4"
        rec["strip"] = f"{k:02d}_strip.jpg"
        recs.append(rec)
        print(f"OBJ {k} {name} heldout {rec['heldout_psnr']:.2f}/{rec['heldout_lpips']:.3f} full12 {rec['full12_psnr']:.2f} "
              f"hull {hull8}/{hull12} {time.time() - t0:.0f}s", flush=True)
        json.dump({"source": a.source, "iters": a.iters, "objects": recs}, open(osp.join(a.out, "gs_consistency.json"), "w"), indent=1)
    keys = ["heldout_psnr", "heldout_ssim", "heldout_lpips", "train8_psnr", "full12_psnr", "full12_lpips"]
    summ = {q: float(np.mean([r[q] for r in recs])) for q in keys}
    json.dump({"source": a.source, "iters": a.iters, "mean": summ, "objects": recs}, open(osp.join(a.out, "gs_consistency.json"), "w"), indent=1)
    print("MEAN", a.source, json.dumps({q: round(v, 4) for q, v in summ.items()}), flush=True)
    print("GSC_DONE", a.out)


if __name__ == "__main__":
    main()
