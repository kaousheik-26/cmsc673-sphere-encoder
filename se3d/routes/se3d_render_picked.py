"""Render picked genlab samples (no regeneration): per index a 12-view strip (jpg) and an orbit video of a 3D Gaussian
Splatting fit on the 12 generated views (panels: nearest generated view | GS at ring height | GS 10 deg higher).
  python -m se3d.routes.se3d_render_picked --samples <genlab row dir> --pick <best20.json> --out <dir>"""
import argparse, json, os, os.path as osp
import numpy as np, torch
from PIL import Image


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--samples", required=True); p.add_argument("--pick", required=True); p.add_argument("--out", required=True)
    a = p.parse_args()
    from se3d.eval.gs_video import visual_hull_points, write_panels
    from se3d.geometry.cameras import orbit_w2c
    from se3d.gs.fit_gsplat import fit_gs, render_gs
    from se3d.routes.se3d_gs_consistency import CANON, K_, canon_cams
    os.makedirs(a.out, exist_ok=True)
    X = torch.load(osp.join(a.samples, "samples.pt"))["x"]
    K = torch.tensor(K_, dtype=torch.float32, device="cuda"); Wc = torch.tensor(canon_cams()[0], dtype=torch.float32, device="cuda")
    best = json.load(open(a.pick))["best"]
    for n, r in enumerate(best):
        x = X[r["i"]].float().cuda() / 255  # [12,3,H,W]
        Image.fromarray((torch.cat(list(x.cpu()), 2).permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)).save(osp.join(a.out, f"gen_{n:02d}.jpg"), quality=90)
        xh = x.permute(0, 2, 3, 1).contiguous(); xyz, col = visual_hull_points(xh, Wc, K)
        if xyz.shape[0] < 500:
            continue
        g = fit_gs(xh, Wc, K, xyz, col, iters=3000, sh_degree=0)
        azs = np.arange(0, 360, 5.0)
        with torch.no_grad():
            rend = lambda el: torch.cat([render_gs(g, torch.tensor(np.stack([orbit_w2c(z, el, CANON[1]) for z in azs[i:i + 12]]), dtype=torch.float32, device="cuda"), K, 256, 256)[0]
                                         for i in range(0, len(azs), 12)]).permute(0, 3, 1, 2).clamp(0, 1)
            write_panels(osp.join(a.out, f"gen_{n:02d}.mp4"), [("generated view (nearest)", x[[int(round(z / 30)) % 12 for z in azs]]),
                                                                ("3D Gaussian splat, ring height", rend(CANON[0])), ("3D Gaussian splat, 10 deg higher", rend(CANON[0] + 10))], fps=15)
        print(f"rendered {n} (sample {r['i']})", flush=True)
    print("PICKED_DONE", a.out, flush=True)


if __name__ == "__main__":
    main()
