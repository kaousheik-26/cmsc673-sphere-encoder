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

runs in the `gsplat` env (torch 2.4, gsplat 1.5.3).

usage:
    python splat/train_sparse.py --scene garden --views 6
"""

import argparse
import json
import math
import os
import os.path as osp
import struct
import time

import imageio.v2 as imageio
import numpy as np
import torch
import torch.nn.functional as F
from gsplat import rasterization
from gsplat.strategy import DefaultStrategy

REPO = osp.dirname(osp.dirname(osp.abspath(__file__)))
SH_C0 = 0.28209479177387814
NUM_PARAMS = {0: 3, 1: 4, 2: 4, 3: 5, 4: 8, 5: 8}  # colmap camera model -> params


"""
colmap binary model
"""


def read_cameras(path):
    cams = {}
    with open(path, "rb") as f:
        for _ in range(struct.unpack("<Q", f.read(8))[0]):
            cid, model, w, h = struct.unpack("<iiQQ", f.read(24))
            n = NUM_PARAMS[model]
            cams[cid] = (model, w, h, struct.unpack("<" + "d" * n, f.read(8 * n)))
    return cams


def read_images(path):
    images = {}
    with open(path, "rb") as f:
        for _ in range(struct.unpack("<Q", f.read(8))[0]):
            iid, qw, qx, qy, qz, tx, ty, tz, cid = struct.unpack("<idddddddi", f.read(64))
            name = b""
            while (c := f.read(1)) != b"\x00":
                name += c
            n2d = struct.unpack("<Q", f.read(8))[0]
            f.seek(24 * n2d, 1)
            images[iid] = (name.decode(), np.array([qw, qx, qy, qz]), np.array([tx, ty, tz]), cid)
    return images


def read_points(path):
    """xyz [N, 3], rgb [N, 3] in [0, 1], and the image ids that see each point"""
    xyz, rgb, seen = [], [], []
    with open(path, "rb") as f:
        for _ in range(struct.unpack("<Q", f.read(8))[0]):
            v = struct.unpack("<QdddBBBd", f.read(43))
            xyz.append(v[1:4])
            rgb.append(v[4:7])
            n = struct.unpack("<Q", f.read(8))[0]
            seen.append(set(np.frombuffer(f.read(8 * n), dtype=np.int32)[0::2].tolist()))
    return np.array(xyz, np.float32), np.array(rgb, np.float32) / 255.0, seen


def qvec_to_rot(q):
    w, x, y, z = q
    return np.array([
        [1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * w * z, 2 * x * z + 2 * w * y],
        [2 * x * y + 2 * w * z, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * w * x],
        [2 * x * z - 2 * w * y, 2 * y * z + 2 * w * x, 1 - 2 * x * x - 2 * y * y],
    ])


def load_scene(scene_dir, image_dir="images_4"):
    """cameras of every photo, sorted by name: name, viewmat [4, 4], K [3, 3]"""
    cams = read_cameras(osp.join(scene_dir, "sparse/0/cameras.bin"))
    images = read_images(osp.join(scene_dir, "sparse/0/images.bin"))
    views = []
    for iid, (name, q, t, cid) in sorted(images.items(), key=lambda kv: kv[1][0]):
        model, w, h, p = cams[cid]
        path = osp.join(scene_dir, image_dir, name)
        H, W = imageio.imread(path).shape[:2] if not views else views[0]["hw"]
        s = W / w
        if model == 0:  # SIMPLE_PINHOLE f cx cy
            fx = fy = p[0]
            cx, cy = p[1], p[2]
        elif model in (1, 4):  # PINHOLE / OPENCV fx fy cx cy (+ distortion, ignored)
            fx, fy, cx, cy = p[:4]
        elif model in (2, 3):  # SIMPLE_RADIAL / RADIAL f cx cy k (ignored)
            fx = fy = p[0]
            cx, cy = p[1], p[2]
        else:
            raise ValueError(f"camera model {model} not supported")
        viewmat = np.eye(4)
        viewmat[:3, :3] = qvec_to_rot(q)
        viewmat[:3, 3] = t
        K = np.array([[fx * s, 0, cx * s], [0, fy * s, cy * s], [0, 0, 1]])
        views.append(dict(id=iid, name=name, path=path, viewmat=viewmat, K=K, hw=(H, W)))
    return views


"""
training
"""


def ssim(a, b, size=11, sigma=1.5):
    """mean ssim of [1, 3, H, W] images in [0, 1], differentiable"""
    g = torch.exp(-((torch.arange(size, device=a.device) - size // 2) ** 2) / (2 * sigma**2))
    g = (g / g.sum())[:, None] @ (g / g.sum())[None, :]
    w = g.expand(3, 1, size, size)
    conv = lambda x: F.conv2d(x, w, padding=size // 2, groups=3)  # noqa: E731
    mu_a, mu_b = conv(a), conv(b)
    var_a, var_b = conv(a * a) - mu_a**2, conv(b * b) - mu_b**2
    cov = conv(a * b) - mu_a * mu_b
    c1, c2 = 0.01**2, 0.03**2
    return (((2 * mu_a * mu_b + c1) * (2 * cov + c2)) / ((mu_a**2 + mu_b**2 + c1) * (var_a + var_b + c2))).mean()


def knn_dist(x, k=3, chunk=2048):
    """mean distance to the k nearest other points"""
    out = []
    for i in range(0, len(x), chunk):
        d = torch.cdist(x[i:i + chunk], x)
        out.append(d.topk(k + 1, largest=False).values[:, 1:].mean(1))
    return torch.cat(out)


def render(params, viewmat, K, hw, sh_degree):
    colors = torch.cat([params["sh0"], params["shN"]], 1)
    img, _, info = rasterization(
        params["means"], params["quats"], torch.exp(params["scales"]), torch.sigmoid(params["opacities"]),
        colors, viewmat[None], K[None], hw[1], hw[0], sh_degree=sh_degree, packed=False,
    )
    return img[0], info


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--scene", required=True)
    p.add_argument("--views", default="6", help="number of training photos, or 'all'")
    p.add_argument("--data_dir", default=osp.join(REPO, "workspace/datasets/mipnerf360"))
    p.add_argument("--out", default=osp.join(REPO, "workspace/splat"))
    p.add_argument("--steps", type=int, default=7000)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    device = "cuda"
    scene_dir = osp.join(args.data_dir, args.scene)
    views = load_scene(scene_dir)
    test = [v for i, v in enumerate(views) if i % 8 == 0]
    pool = [v for i, v in enumerate(views) if i % 8 != 0]
    if args.views == "all":
        train = pool
    else:
        idx = np.round(np.linspace(0, len(pool) - 1, int(args.views))).astype(int)
        train = [pool[i] for i in idx]

    # scene scale from the training cameras
    centers = np.stack([-v["viewmat"][:3, :3].T @ v["viewmat"][:3, 3] for v in train])
    scene_scale = float(np.linalg.norm(centers - centers.mean(0), axis=1).max() * 1.1) or 1.0

    # gaussians from the colmap points seen by the training photos
    xyz, rgb, seen = read_points(osp.join(scene_dir, "sparse/0/points3D.bin"))
    train_ids = {v["id"] for v in train}
    keep = np.array([bool(s & train_ids) for s in seen])
    xyz, rgb = torch.tensor(xyz[keep], device=device), torch.tensor(rgb[keep], device=device)
    n = len(xyz)
    params = torch.nn.ParameterDict({
        "means": torch.nn.Parameter(xyz),
        "scales": torch.nn.Parameter(torch.log(knn_dist(xyz).clamp(min=1e-7))[:, None].repeat(1, 3)),
        "quats": torch.nn.Parameter(torch.tensor([1.0, 0, 0, 0], device=device).repeat(n, 1)),
        "opacities": torch.nn.Parameter(torch.logit(torch.full((n,), 0.1, device=device))),
        "sh0": torch.nn.Parameter(((rgb - 0.5) / SH_C0)[:, None, :]),
        "shN": torch.nn.Parameter(torch.zeros(n, 15, 3, device=device)),
    })
    lrs = {"means": 1.6e-4 * scene_scale, "scales": 5e-3, "quats": 1e-3, "opacities": 5e-2,
           "sh0": 2.5e-3, "shN": 2.5e-3 / 20}
    optimizers = {k: torch.optim.Adam([{"params": params[k], "lr": lr, "name": k}], eps=1e-15)
                  for k, lr in lrs.items()}
    mean_lr = torch.optim.lr_scheduler.ExponentialLR(optimizers["means"], gamma=0.01 ** (1.0 / args.steps))
    strategy = DefaultStrategy(refine_stop_iter=int(args.steps * 0.7), verbose=False)
    strategy.check_sanity(params, optimizers)
    state = strategy.initialize_state(scene_scale=scene_scale)

    tensor = lambda v: (torch.tensor(v["viewmat"], dtype=torch.float32, device=device),  # noqa: E731
                        torch.tensor(v["K"], dtype=torch.float32, device=device))
    cams = [tensor(v) for v in train]
    gts = [torch.tensor(imageio.imread(v["path"])[..., :3], device=device).float() / 255 for v in train]

    t0 = time.time()
    for step in range(args.steps):
        i = np.random.randint(len(train))
        sh_degree = min(step // 1000, 3)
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
            img, _ = render(params, *tensor(v), v["hw"], 3)
            img = img.clamp(0, 1)
            gt = torch.tensor(imageio.imread(v["path"])[..., :3], device=device).float() / 255
            psnrs[v["name"]] = -10 * math.log10(((img - gt) ** 2).mean().item())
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
