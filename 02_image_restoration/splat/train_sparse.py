"""
train a gaussian splat of one mip-nerf 360 scene from a few photos and render
the held-out test views, to get (render with artifacts, real photo) pairs.

    test views    every 8th photo (sorted by name), the standard split
    train views   --views photos spread evenly over the rest, or all of them
    init          the scene's colmap points, keeping only points seen by a
                  training photo, so sparse runs don't get geometry from
                  photos they never saw

writes, under <out>/<scene>/<views>/:
    renders/<name>.png    the test views as rendered
    metrics.json          psnr per test view, number of gaussians, settings

runs in the `gsplat` env (torch 2.4, gsplat 1.5.3), on one gpu.

usage:
    python 02_image_restoration/splat/train_sparse.py --scene garden --views 6
"""

import argparse
import json
import math
import os
import os.path as osp
import sys
import time

import imageio.v2 as imageio
import numpy as np
import torch
from gsplat import rasterization
from gsplat.strategy import DefaultStrategy

GROUP = osp.dirname(osp.dirname(osp.abspath(__file__)))  # 02_image_restoration: sphere_ir, baselines, splat
REPO = osp.dirname(GROUP)  # repository root: the shared sphere package and workspace/
sys.path[:0] = [GROUP, REPO]

from splat.colmap import load_scene, read_points  # noqa: E402
from splat.training import camera_spread, init_gaussians, split_views, ssim, visible_points  # noqa: E402

# learning rates per parameter group (the means' scales with the scene)
LEARNING_RATES = {"means": 1.6e-4, "scales": 5e-3, "quats": 1e-3, "opacities": 5e-2, "sh0": 2.5e-3,
                  "shN": 2.5e-3 / 20}


def render(params, viewmat, K, hw, sh_degree):
    """render one view [H, W, 3] with gsplat, and gsplat's info for densification"""
    colors = torch.cat([params["sh0"], params["shN"]], 1)
    img, _, info = rasterization(
        params["means"], params["quats"], torch.exp(params["scales"]), torch.sigmoid(params["opacities"]),
        colors, viewmat[None], K[None], hw[1], hw[0], sh_degree=sh_degree, packed=False,
    )
    return img[0], info


def read_rgb(path, device):
    """an image file as [H, W, 3] float in [0, 1]"""
    return torch.tensor(imageio.imread(path)[..., :3], device=device).float() / 255


def main():
    """train one scene from --views photos and render its test views"""
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--scene", required=True)
    p.add_argument("--views", default="6", help="number of training photos, or 'all'")
    p.add_argument("--data_dir", default=osp.join(REPO, "workspace/datasets/mipnerf360"))
    p.add_argument("--out", default=osp.join(REPO, "workspace/splat"))
    p.add_argument("--steps", type=int, default=7000)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)  # which training photo each step uses
    device = "cuda"
    scene_dir = osp.join(args.data_dir, args.scene)
    test, train = split_views(load_scene(scene_dir), args.views)
    scene_scale = camera_spread(train)

    xyz, rgb, seen = read_points(osp.join(scene_dir, "sparse/0/points3D.bin"))
    keep = visible_points(seen, {v["id"] for v in train})
    params = init_gaussians(xyz[keep], rgb[keep], device)
    n = len(params["means"])
    lrs = {k: lr * (scene_scale if k == "means" else 1) for k, lr in LEARNING_RATES.items()}
    optimizers = {k: torch.optim.Adam([{"params": params[k], "lr": lr, "name": k}], eps=1e-15)
                  for k, lr in lrs.items()}
    mean_lr = torch.optim.lr_scheduler.ExponentialLR(optimizers["means"], gamma=0.01 ** (1.0 / args.steps))
    strategy = DefaultStrategy(refine_stop_iter=int(args.steps * 0.7), verbose=False)
    strategy.check_sanity(params, optimizers)
    state = strategy.initialize_state(scene_scale=scene_scale)

    def camera(v):
        """a view's viewmat and K as float32 tensors on the gpu"""
        return (torch.tensor(v["viewmat"], dtype=torch.float32, device=device),
                torch.tensor(v["K"], dtype=torch.float32, device=device))

    cams = [camera(v) for v in train]
    gts = [read_rgb(v["path"], device) for v in train]

    t0 = time.time()
    for step in range(args.steps):
        i = int(rng.integers(len(train)))
        sh_degree = min(step // 1000, 3)  # add one harmonic degree every 1000 steps
        img, info = render(params, *cams[i], train[i]["hw"], sh_degree)
        strategy.step_pre_backward(params, optimizers, state, step, info)
        a, b = img.permute(2, 0, 1)[None], gts[i].permute(2, 0, 1)[None]
        loss = 0.8 * (a - b).abs().mean() + 0.2 * (1 - ssim(a, b))
        loss.backward()
        for opt in optimizers.values():
            opt.step()
            opt.zero_grad(set_to_none=True)
        mean_lr.step()
        strategy.step_post_backward(params, optimizers, state, step, info, packed=False)
    train_time = time.time() - t0

    out = osp.join(args.out, args.scene, str(args.views))
    os.makedirs(osp.join(out, "renders"), exist_ok=True)
    psnrs = {}
    with torch.no_grad():
        for v in test:
            img = render(params, *camera(v), v["hw"], 3)[0].clamp(0, 1)
            psnrs[v["name"]] = -10 * math.log10(((img - read_rgb(v["path"], device)) ** 2).mean().item())
            imageio.imwrite(osp.join(out, "renders", osp.splitext(v["name"])[0] + ".png"),
                            (img.cpu().numpy() * 255).round().astype(np.uint8))
    meta = {"scene": args.scene, "views": args.views, "train": [v["name"] for v in train],
            "test": [v["name"] for v in test], "init_points": n, "gaussians": len(params["means"]),
            "steps": args.steps, "train_seconds": round(train_time), "psnr": psnrs,
            "psnr_mean": float(np.mean(list(psnrs.values())))}
    with open(osp.join(out, "metrics.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print(f"{args.scene} views={args.views}: {len(train)} train, {len(test)} test, {n} init points -> "
          f"{meta['gaussians']} gaussians, {train_time:.0f}s, test psnr {meta['psnr_mean']:.2f}", flush=True)


if __name__ == "__main__":
    main()
