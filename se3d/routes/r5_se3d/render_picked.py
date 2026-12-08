"""
Render picked scoreboard samples (no new sampling): for every entry of a pick file (pick_best.py), a 12-view strip
(gen_XX.jpg) and an orbit video of a 3DGS fit on the 12 generated views (gen_XX.mp4; panels: nearest generated view |
3DGS at ring height | 3DGS 10 deg higher).

Command line:
    python -m se3d.routes.r5_se3d.render_picked --samples <scoreboard method dir> --pick <dir>/best20.json --out <dir>
"""
import argparse
import json
import os
import os.path as osp

import torch


def main(argv=None):
    """Write a 12-view strip and a 3DGS orbit video for every picked sample."""
    p = argparse.ArgumentParser(description="Strips + 3DGS orbit videos of picked scoreboard samples.")
    p.add_argument("--samples", required=True, help="scoreboard method folder with samples.pt")
    p.add_argument("--pick", required=True, help="pick json with a 'best' list of {'i': sample index}")
    p.add_argument("--out", required=True)
    p.add_argument("--iters", type=int, default=3000, help="3DGS steps per object")
    a = p.parse_args(argv)
    from se3d.routes.r5_se3d.gs_consistency import CANON, K_, canon_cams, fit_views, orbit_video, save_rows
    os.makedirs(a.out, exist_ok=True)
    X = torch.load(osp.join(a.samples, "samples.pt"))["x"]
    K = torch.tensor(K_, dtype=torch.float32, device="cuda"); Wc = torch.tensor(canon_cams()[0], dtype=torch.float32, device="cuda")
    for n, r in enumerate(json.load(open(a.pick))["best"]):
        x = X[r["i"]].float().cuda() / 255  # [12, 3, H, W]
        save_rows(osp.join(a.out, f"gen_{n:02d}.jpg"), [x], quality=90)
        g, _ = fit_views(x, Wc, K, list(range(12)), a.iters, ball_if_empty=False)
        if g is None:
            continue
        with torch.no_grad():
            orbit_video(osp.join(a.out, f"gen_{n:02d}.mp4"), x, g, K, CANON[0], CANON[1], step=5.0, up=10.0, fps=15,
                        labels=("generated view (nearest)", "3D Gaussian splat, ring height", "3D Gaussian splat, 10 deg higher"))
        print(f"rendered {n} (sample {r['i']})", flush=True)
    print("PICKED_DONE", a.out, flush=True)


if __name__ == "__main__":
    main()
