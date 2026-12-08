"""
3D consistency of 12-view object sets, measured with a per-object 3D Gaussian Splatting (3DGS) fit.

A set of 12 views is "3D consistent" if one 3D object explains all of them. We fit 3DGS (gsplat, se3d/gs/fit_gsplat.py;
init = visual hull of the views, SH degree 0, white background) and score:
  held-out test : fit on 8 ring views (TR), render the other 4 (TE = 60/150/240/330 deg), PSNR / SSIM / LPIPS against
                  those 4 images. One consistent object -> high scores.
  full fit      : fit on all 12 views; how well ONE 3D model explains all of them. Orbit videos at ring height and
                  25 deg higher (a height never seen in the views).
Sources (same protocol for each, chosen with --source):
  gt          real G-Objaverse views of test objects, their true cameras            (reference: real = consistent)
  gt_canon    the same real views with the canonical camera (elev 0, radius 1.735)  (cost of not knowing the camera)
  recon       SE3D encode -> decode of those real views, true cameras
  gen_best    the best SE3D generations of a gen_select.json (sample.py), canonical camera
  gen_random  random SE3D generations from the same pool, canonical camera

Command line:
    python -m se3d.routes.r5_se3d.gs_consistency --source gt --out <dir> [--n 50 --iters 2000 --videos 8]
Outputs in --out: XX_strip.jpg (input | 8-view fit | 12-view fit), XX_orbit.mp4, gs_consistency.json (per object + mean).

The helpers (cameras, fit_views, render_views, orbit_video) are shared by scoreboard.py, show.py and render_picked.py.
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

from se3d.geometry.cameras import orbit_w2c
from se3d.routes.r5_se3d.data import LOW_RING, load_views

VIEWS = LOW_RING  # G-Objaverse low ring, view 27 = azimuth 0, 30 deg apart
TR, TE = [0, 1, 3, 4, 6, 7, 9, 10], [2, 5, 8, 11]  # fit views / held-out views (60 / 150 / 240 / 330 deg)
K_ = [[355.5336866658778, 0.0, 128.0], [0.0, 355.5336866658778, 128.0], [0.0, 0.0, 1.0]]  # G-Objaverse intrinsics, 256 px
CANON = (0.0, 1.735)  # (elevation deg, radius): median low-ring camera over 1,000 training objects


def true_cams(d):
    """True low-ring cameras of object folder d -> (w2c [12, 4, 4], elevation deg, radius) from its cameras.json."""
    F = {f["view"]: f for f in json.load(open(osp.join(d, "cameras.json")))["frames"]}
    W = np.stack([np.array(F[v]["w2c"]) for v in VIEWS])
    c = -W[0, :3, :3].T @ W[0, :3, 3]; r = float(np.linalg.norm(c))
    return W, math.degrees(math.asin(c[2] / r)), r


def canon_cams():
    """Canonical ring cameras for generated objects (true cameras unknown) -> (w2c [12, 4, 4], elevation, radius)."""
    return np.stack([orbit_w2c(30.0 * k, CANON[0], CANON[1]) for k in range(12)]), CANON[0], CANON[1]


def nearest_view(azs):
    """Azimuths (deg) -> index of the nearest of the 12 ring views (30 deg apart)."""
    return [int(round(z / 30)) % 12 for z in azs]


def orbit_cams(azs, el, rad, device="cuda"):
    """Orbit cameras looking at the origin -> w2c tensor [len(azs), 4, 4]."""
    return torch.tensor(np.stack([orbit_w2c(z, el, rad) for z in azs]), dtype=torch.float32, device=device)


def fit_views(x, W, K, idx, iters, ball_if_empty=True):
    """Fit 3DGS on views idx of x [12, 3, H, W] (in [0, 1]) with cameras W [12, 4, 4] and intrinsics K [3, 3].
    Init = visual hull points. If the hull has < 500 points (the views disagree on the silhouette) the fit starts from
    a random ball, or returns None when ball_if_empty=False. Returns (gaussians or None, hull point count)."""
    from se3d.eval.gs_video import visual_hull_points
    from se3d.gs.fit_gsplat import fit_gs
    xh = x[idx].permute(0, 2, 3, 1).contiguous()
    xyz, col = visual_hull_points(xh, W[idx], K)
    hull = int(xyz.shape[0])
    if hull < 500:
        if not ball_if_empty:
            return None, hull
        xyz = (torch.rand(20000, 3, device=x.device) * 2 - 1) * 0.45; col = torch.full_like(xyz, 0.5)
    return fit_gs(xh, W[idx], K, xyz, col, iters=iters, sh_degree=0), hull


def render_views(gs, W, K):
    """Render gaussians gs from cameras W [N, 4, 4] -> [N, 3, 256, 256] in [0, 1] (12 cameras per call)."""
    from se3d.gs.fit_gsplat import render_gs
    return torch.cat([render_gs(gs, W[i:i + 12], K, 256, 256)[0] for i in range(0, len(W), 12)]).permute(0, 3, 1, 2).clamp(0, 1)


def orbit_video(path, x, gs, K, el, rad, step=7.5, up=25.0, fps=12,
                labels=("input view (nearest)", "GS, ring height", "GS, 25 deg higher (unseen)")):
    """Write a 3-panel orbit video: nearest input view | 3DGS at ring height | 3DGS `up` degrees higher."""
    from se3d.eval.gs_video import write_panels
    azs = np.arange(0, 360, step)
    ring = render_views(gs, orbit_cams(azs, el, rad, x.device), K)
    high = render_views(gs, orbit_cams(azs, el + up, rad, x.device), K)
    write_panels(path, [(labels[0], x[nearest_view(azs)]), (labels[1], ring), (labels[2], high)], fps=fps)


def save_rows(path, rows, quality=88):
    """Save image rows (each [V, 3, H, W] in [0, 1]; views side by side, rows stacked) as a jpg."""
    t = torch.cat([torch.cat(list(r), 2) for r in rows], 1)
    Image.fromarray((t.permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)).save(path, quality=quality)


def main(argv=None):
    """Run the 3DGS consistency test on one source (real, reconstructed or generated views) and save per-object scores."""
    p = argparse.ArgumentParser(description="3DGS consistency test of 12-view object sets (see the module docstring).")
    p.add_argument("--source", required=True, choices=["gt", "gt_canon", "recon", "gen_best", "gen_random"])
    p.add_argument("--out", required=True)
    p.add_argument("--n", type=int, default=50)
    p.add_argument("--iters", type=int, default=2000, help="3DGS optimisation steps per fit")
    p.add_argument("--videos", type=int, default=8)
    p.add_argument("--split", default="/fs/nexus-scratch/vinayakg/se3d/data/r5_split_250.json")
    p.add_argument("--ckpt", default="/fs/nexus-scratch/vinayakg/se3d/ckpt/se3d_obj10k_step100000_ema.pt")
    p.add_argument("--gensel", default="/fs/nexus-scratch/vinayakg/se3d/results/r5_sphere3d/se3d_genselect_step100000/gen_select.json")
    a = p.parse_args(argv)
    from se3d.eval.metrics import lpips, psnr, ssim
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
        from se3d.routes.r5_se3d.model import load_se3d
        from se3d.routes.r5_se3d.sample import CONFIGS, generate
        from se3d.se2.wrapper import SE2
        se2 = SE2("large-fdlite-256")
        m, ck = load_se3d(a.ckpt)
        assert ck["views"] == VIEWS
        dec = lambda zv: torch.cat([se2.to01(se2.decode(c, None, 0.0)) for c in zv.split(12)]).clamp(0, 1)

    # for every object: get its 12 views and cameras, fit 3DGS on 8 and on 12 views, score, save a strip (+ video)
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
        g8, hull8 = fit_views(x, W, K, TR, a.iters)
        g12, hull12 = fit_views(x, W, K, list(range(12)), a.iters)
        with torch.no_grad():
            r8, r12 = render_views(g8, W, K), render_views(g12, W, K)
            rec = {"name": name, "config": cfg, "elev": el, "radius": rad, "hull8": hull8, "hull12": hull12, "n_gauss12": g12.n,
                   "heldout_psnr": psnr(r8[TE], x[TE]).mean().item(), "heldout_ssim": ssim(r8[TE], x[TE]).mean().item(),
                   "heldout_lpips": lpips(r8[TE], x[TE]).mean().item(), "train8_psnr": psnr(r8[TR], x[TR]).mean().item(),
                   "full12_psnr": psnr(r12, x).mean().item(), "full12_lpips": lpips(r12, x).mean().item()}
            save_rows(osp.join(a.out, f"{k:02d}_strip.jpg"), (x, r8, r12))
            if k < a.videos:
                orbit_video(osp.join(a.out, f"{k:02d}_orbit.mp4"), x, g12, K, el, rad)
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
