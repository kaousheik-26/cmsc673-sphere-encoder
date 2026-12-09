"""
gaussian splat setup and losses that need no rasterizer (pure torch / numpy),
used by train_sparse.py.

    split_views(views, n_train)       standard test split, evenly spread training photos
    camera_spread(views)              scene scale from the training camera centers
    visible_points(seen, train_ids)   which colmap points a training photo sees
    init_gaussians(xyz, rgb, device)  initial splat parameters from points
    ssim(a, b)                        differentiable ssim for the training loss
    knn_dist(x)                       mean distance to the nearest points

usage:
    test, train = split_views(views, 6)
    params = init_gaussians(xyz[keep], rgb[keep], "cuda")
"""

import numpy as np
import torch
import torch.nn.functional as F

SH_C0 = 0.28209479177387814  # degree-0 spherical harmonic constant


def split_views(views, n_train):
    """the standard mip-nerf 360 split: every 8th photo (by name) is a test
    view. n_train training photos are spread evenly over the rest, or all of
    them for n_train "all". returns (test, train)"""
    test = [v for i, v in enumerate(views) if i % 8 == 0]
    pool = [v for i, v in enumerate(views) if i % 8 != 0]
    if n_train == "all":
        return test, pool
    idx = np.round(np.linspace(0, len(pool) - 1, int(n_train))).astype(int)
    return test, [pool[i] for i in idx]


def camera_spread(views):
    """1.1 x the largest distance of a camera center from their mean (1 if
    all cameras coincide): the scene scale the splat learning rates use"""
    centers = np.stack([-v["viewmat"][:3, :3].T @ v["viewmat"][:3, 3] for v in views])
    return float(np.linalg.norm(centers - centers.mean(0), axis=1).max() * 1.1) or 1.0


def visible_points(seen, train_ids):
    """a boolean mask of the points seen by at least one training photo, so a
    sparse run gets no geometry from photos it never saw"""
    return np.array([bool(s & train_ids) for s in seen])


def knn_dist(x, k=3, chunk=2048):
    """per point of x [N, 3], the mean distance to its k nearest other points"""
    out = []
    for i in range(0, len(x), chunk):
        d = torch.cdist(x[i:i + chunk], x)
        out.append(d.topk(k + 1, largest=False).values[:, 1:].mean(1))  # skip itself
    return torch.cat(out)


def init_gaussians(xyz, rgb, device):
    """one gaussian per point: isotropic, sized by the distance to its
    neighbors, opacity 0.1, colored by the point (degree-0 harmonics)"""
    xyz = torch.as_tensor(xyz, device=device)
    rgb = torch.as_tensor(rgb, device=device)
    n = len(xyz)
    return torch.nn.ParameterDict({
        "means": torch.nn.Parameter(xyz),
        "scales": torch.nn.Parameter(torch.log(knn_dist(xyz).clamp(min=1e-7))[:, None].repeat(1, 3)),
        "quats": torch.nn.Parameter(torch.tensor([1.0, 0, 0, 0], device=device).repeat(n, 1)),
        "opacities": torch.nn.Parameter(torch.logit(torch.full((n,), 0.1, device=device))),
        "sh0": torch.nn.Parameter(((rgb - 0.5) / SH_C0)[:, None, :]),
        "shN": torch.nn.Parameter(torch.zeros(n, 15, 3, device=device)),
    })


def ssim(a, b, size=11, sigma=1.5):
    """mean ssim of two [1, 3, H, W] images in [0, 1], differentiable (gaussian
    window of size x size)"""
    g = torch.exp(-((torch.arange(size, device=a.device) - size // 2) ** 2) / (2 * sigma**2))
    g = (g / g.sum())[:, None] @ (g / g.sum())[None, :]
    w = g.expand(3, 1, size, size)

    def conv(x):
        """per-channel gaussian smoothing"""
        return F.conv2d(x, w, padding=size // 2, groups=3)

    mu_a, mu_b = conv(a), conv(b)
    var_a, var_b = conv(a * a) - mu_a**2, conv(b * b) - mu_b**2
    cov = conv(a * b) - mu_a * mu_b
    c1, c2 = 0.01**2, 0.03**2
    num = (2 * mu_a * mu_b + c1) * (2 * cov + c2)
    den = (mu_a**2 + mu_b**2 + c1) * (var_a + var_b + c2)
    return (num / den).mean()
