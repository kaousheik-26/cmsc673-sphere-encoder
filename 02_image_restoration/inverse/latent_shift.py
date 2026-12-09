"""
does subtracting a damage's mean latent shift undo it, inside the restoration
loop?

for each damage type and strength:
    1. on 64 train images, the damage direction d is the mean shift between
       the latent of the damaged image and the latent of the clean one
       (latents scaled to unit norm). the damaged image is what the
       restoration loop encodes in its first pass (op.init(y))
    2. the first pass decodes z - alpha * |z| * d instead of z (alpha = 0 is
       the usual pass). alpha is chosen by lpips of the plain loop on 32 other
       train images, separately for each damage type and strength
    3. on validation images, score against the clean image for every alpha:
       one pass with no anchor, one pass with the anchor, and the task's full
       recommended loop (sphere_ir/tasks.py) with the correction in its first
       pass. also the latent angle to the clean latent

writes shift_summary.json to <dev_dir>/inverse/<job_dir>/latent/.

usage:
    python 02_image_restoration/inverse/latent_shift.py
"""

import argparse
import json
import os
import os.path as osp
import sys

import torch

GROUP = osp.dirname(osp.dirname(osp.abspath(__file__)))  # 02_image_restoration: sphere_ir, baselines, splat
REPO = osp.dirname(GROUP)  # repository root: the shared sphere package and workspace/
sys.path[:0] = [GROUP, REPO]

from sphere_ir.data import load_images  # noqa: E402
from sphere_ir.degradations import Operator  # noqa: E402
from sphere_ir.latents import ALPHA_GRID, angle_deg, corrected, mean_shift  # noqa: E402
from sphere_ir.metrics import Metrics  # noqa: E402
from sphere_ir.model import load_model, null_labels, project  # noqa: E402
from sphere_ir.restoration import encode_damaged, restore_from_latent  # noqa: E402
from sphere_ir.tasks import DAMAGES, STUDIED  # noqa: E402


def score(model, ptdtype, metrics, null, z_raw, data, clean, op, mu, passes, seed):
    """mean psnr and lpips over clean of `passes` passes (anchored when mu > 0)
    whose first pass decodes z_raw. data is encode_damaged's output for clean,
    which gives each batch's damaged image and haze map"""
    ps, lp = [], []
    for b in range(0, clean.shape[0], 8):
        op.t = data["t"][b // 8]
        torch.manual_seed(seed * 100003 + b)
        x = restore_from_latent(model, z_raw[b:b + 8], data["y"][b:b + 8], null, op, mu, passes,
                                ptdtype)
        m = metrics(x, clean[b:b + 8])
        ps.append(m[0])
        lp.append(m[2])
    return {"psnr": torch.cat(ps).mean().item(), "lpips": torch.cat(lp).mean().item()}


def ceiling(model, ptdtype, metrics, null, val):
    """mean psnr and lpips of the clean images passed once through the model:
    the best a pure latent fix can reach"""
    parts = [metrics(project(model, val[b:b + 8], null, 0.0, ptdtype), val[b:b + 8])
             for b in range(0, val.shape[0], 8)]
    return {"psnr": torch.cat([c[0] for c in parts]).mean().item(),
            "lpips": torch.cat([c[2] for c in parts]).mean().item()}


def main():
    """learn each damage's direction, score the fix at every alpha, save the summary"""
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--tasks", nargs="+", default=list(STUDIED), choices=list(STUDIED))
    p.add_argument("--dev_dir", default=osp.join(REPO, "workspace"))
    p.add_argument("--job_dir", default="sphere2-large-flowers-512px")
    p.add_argument("--num_train", type=int, default=64, help="images for the direction")
    p.add_argument("--num_select", type=int, default=32, help="other train images to pick alpha")
    p.add_argument("--num_val", type=int, default=32)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    device = "cuda"
    model, cfg, ptdtype = load_model(args.dev_dir, args.job_dir, device)
    data_dir = osp.join(args.dev_dir, "datasets", cfg.dataset_name)
    train, _, _ = load_images(data_dir, "train", args.num_train + args.num_select, cfg.image_size)
    train, select = train[:args.num_train].to(device), train[args.num_train:].to(device)
    val, _, _ = load_images(data_dir, "val", args.num_val, cfg.image_size)
    val = val.to(device)
    null = null_labels(model, 8, device)
    metrics = Metrics(device)

    out_dir = osp.join(args.dev_dir, "inverse", args.job_dir, "latent")
    os.makedirs(out_dir, exist_ok=True)
    summary_path = osp.join(out_dir, "shift_summary.json")
    summary = json.load(open(summary_path)) if osp.exists(summary_path) else {}
    for task in args.tasks:
        damage = DAMAGES[task]
        rows = []
        ceil = ceiling(model, ptdtype, metrics, null, val)
        for level in damage.levels:
            op = Operator(task, level, cfg.image_size, device, damage.noise, "patchy")
            tr = encode_damaged(model, ptdtype, train, op, args.seed + 1)
            d = mean_shift(tr["z_in"], tr["z_clean"])  # [1, N, D]
            # pick alpha on held-out train images, by lpips of the plain loop
            se = encode_damaged(model, ptdtype, select, op, args.seed + 2)
            sel = {a: score(model, ptdtype, metrics, null, corrected(se["z_in"], d, a), se,
                            select, op, 0.0, 1, args.seed)["lpips"] for a in ALPHA_GRID}
            alpha = min(sel, key=sel.get)

            va = encode_damaged(model, ptdtype, val, op, args.seed)
            deg = metrics(va["y"], val)
            mu = damage.anchor_weight
            row = {"level": level, "alpha": alpha, "select_lpips": {f"{a:g}": v for a, v in sel.items()},
                   "degraded": {"psnr": deg[0].mean().item(), "lpips": deg[2].mean().item()},
                   "recommended": {"mu": mu, "passes": damage.passes}, "alphas": {}}
            for a in ALPHA_GRID:
                z = corrected(va["z_in"], d, a)
                res = {"angle": angle_deg(va["z_clean"].flatten(1), z.flatten(1), 1).median().item(),
                       "loop": score(model, ptdtype, metrics, null, z, va, val, op, 0.0, 1, args.seed)}
                if mu:
                    res["anchored"] = score(model, ptdtype, metrics, null, z, va, val, op, mu, 1, args.seed)
                if damage.passes > 1:
                    res["recommended"] = score(model, ptdtype, metrics, null, z, va, val, op, mu,
                                               damage.passes, args.seed)
                row["alphas"][f"{a:g}"] = res
            rows.append(row)

            b0, ba = row["alphas"]["0"], row["alphas"][f"{alpha:g}"]
            changes = "".join(f" | {k} {b0[k]['psnr']:.2f}/{b0[k]['lpips']:.3f} -> "
                              f"{ba[k]['psnr']:.2f}/{ba[k]['lpips']:.3f}"
                              for k in ("loop", "anchored", "recommended") if k in b0)
            print(f"{task} {level:g}: alpha {alpha:g} | angle {b0['angle']:.1f} -> {ba['angle']:.1f} deg"
                  + changes, flush=True)
        summary[task] = {"name": damage.name, "ceiling": ceil, "levels": rows}

    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=1)
    print(f"saved {summary_path}")


if __name__ == "__main__":
    main()
