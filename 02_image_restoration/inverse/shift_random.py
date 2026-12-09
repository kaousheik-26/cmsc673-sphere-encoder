"""
the one-step latent fix when the damage strength is random and unknown.

every validation image gets its own strength, drawn uniformly over the range
tested before (blur 2 to 12px, noise std 0.1 to 0.5, haze densest patch 50%
to 10%, too bright x1.5 to x4). the fix (encode, subtract the damage
direction once with alpha 1, decode) is run with four choices of direction:
    none       plain encode, decode
    random     one direction per damage type, from 64 train images damaged
               at random strengths. needs no strength
    heaviest   the direction for the heaviest strength (the method of
               shift_direct.py used blindly)
    exact      from 64 train images damaged at the image's own strength (an
               oracle that knows the strength)

writes random_strength.csv (per image), random_strength.json (means, overall
and by thirds of strength) and random_<task>.png to
<dev_dir>/inverse/<job_dir>/latent/.

usage:
    python 02_image_restoration/inverse/shift_random.py
"""

import argparse
import csv
import json
import os.path as osp
import sys

import torch

GROUP = osp.dirname(osp.dirname(osp.abspath(__file__)))  # 02_image_restoration: sphere_ir, baselines, splat
REPO = osp.dirname(GROUP)  # repository root: the shared sphere package and workspace/
sys.path[:0] = [GROUP, REPO]

from sphere_ir.data import load_images  # noqa: E402
from sphere_ir.degradations import Operator, degrade_each, random_levels  # noqa: E402
from sphere_ir.figures import draw_figure  # noqa: E402
from sphere_ir.latents import corrected, mean_shift  # noqa: E402
from sphere_ir.metrics import Metrics  # noqa: E402
from sphere_ir.model import batched, decode, encode_raw, latent, load_model, null_labels  # noqa: E402
from sphere_ir.tasks import DAMAGES, STUDIED, heaviest, strength_groups  # noqa: E402

METHODS = ["none", "random", "heaviest", "exact"]
COLUMN_NAMES = {"damaged": "Damaged", "none": "No fix|(encode, decode)",
                "random": "Fix, random-strength|direction", "heaviest": "Fix, heaviest-strength|direction",
                "exact": "Fix, exact-strength|direction (oracle)"}


def group_means(scores, groups, levels, label):
    """mean psnr / lpips of every method in every group, with the strength range
    of each third. scores maps method -> (psnr, ssim, lpips) per image"""
    return {
        g: {"n": len(ix),
            "strength": [label(levels[ix[0]]), label(levels[ix[-1]])] if g != "all" else None,
            **{k: {"psnr": scores[k][0][ix].mean().item(), "lpips": scores[k][2][ix].mean().item()}
               for k in scores}}
        for g, ix in groups.items()
    }


def main():
    """fixed-strength vs random-strength directions on randomly damaged images"""
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--tasks", nargs="+", default=list(STUDIED), choices=list(STUDIED))
    p.add_argument("--dev_dir", default=osp.join(REPO, "workspace"))
    p.add_argument("--job_dir", default="sphere2-large-flowers-512px")
    p.add_argument("--num_train", type=int, default=64)
    p.add_argument("--num_val", type=int, default=96)
    p.add_argument("--tile", type=int, default=384)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    device = "cuda"
    model, cfg, ptdtype = load_model(args.dev_dir, args.job_dir, device)
    size = cfg.image_size
    data_dir = osp.join(args.dev_dir, "datasets", cfg.dataset_name)
    train = load_images(data_dir, "train", args.num_train, size)[0].to(device)
    val, _, names = load_images(data_dir, "val", args.num_val, size)
    val = val.to(device)
    metrics = Metrics(device)
    z_train = batched(lambda x: latent(model, x, ptdtype), train, bs=16)
    encode = lambda x: encode_raw(model, x, ptdtype)  # noqa: E731

    out_dir = osp.join(args.dev_dir, "inverse", args.job_dir, "latent")
    rows, summary = [], {}
    for task in args.tasks:
        damage, label = DAMAGES[task], DAMAGES[task].label_fine
        levels = random_levels(task, len(val), args.seed)
        y = degrade_each(task, val, levels, size, device, damage.noise, args.seed)
        z_val = batched(encode, y, bs=16)

        # the three directions
        train_levels = random_levels(task, len(train), args.seed + 1)
        y_train = degrade_each(task, train, train_levels, size, device, damage.noise, args.seed + 1)
        d = {"random": mean_shift(batched(encode, y_train, bs=16), z_train)}
        heavy = Operator(task, heaviest(task), size, device, damage.noise, "patchy")
        y_heavy = heavy.degrade(train, torch.Generator().manual_seed(1))
        d["heaviest"] = mean_shift(batched(encode, y_heavy, bs=16), z_train)
        exact = []
        for lv in levels:
            op = Operator(task, lv, size, device, damage.noise, "patchy")
            y_exact = op.degrade(train, torch.Generator().manual_seed(1))
            exact.append(mean_shift(batched(encode, y_exact, bs=16), z_train))
        d["exact"] = torch.cat(exact)

        # fix with each direction, score every image
        results = {"damaged": y}
        for m in METHODS:
            zs = z_val if m == "none" else corrected(z_val, d[m], 1.0)
            results[m] = batched(lambda z: decode(model, z, null_labels(model, len(z), device), ptdtype), zs)
        scores = {k: metrics(v, val) for k, v in results.items()}
        for i in range(len(val)):
            for k, (psnr, _, lp) in scores.items():
                rows.append(dict(task=task, image=names[i], level=round(levels[i], 4), method=k,
                                 psnr=round(float(psnr[i]), 3), lpips=round(float(lp[i]), 4)))

        # means, overall and by thirds of strength (mild, medium, heavy)
        groups = strength_groups(task, levels)
        summary[task] = {"name": damage.name, "range": [label(min(levels)), label(max(levels))],
                         "groups": group_means(scores, groups, levels, label)}
        for g in ["all", "mild", "medium", "heavy"]:
            s = summary[task]["groups"][g]
            print(f"{task} {g:6s} " + " | ".join(
                f"{k} {s[k]['psnr']:.2f}/{s[k]['lpips']:.3f}" for k in ["damaged"] + METHODS), flush=True)

        # figure: four images spread over the strength range
        order = groups["all"]
        pick = [order[round(q * (len(order) - 1))] for q in (0, 1 / 3, 2 / 3, 1)]
        idx = torch.tensor(pick, device=device)
        cols = [("Clean", val[idx], None, None)]
        for k in ["damaged"] + METHODS:
            psnr, _, lp = metrics(results[k][idx], val[idx])
            cols.append((COLUMN_NAMES[k], results[k][idx], psnr, lp))
        title = (f"{damage.name} at a random strength ({label(min(levels))} to {label(max(levels))}): "
                 f"one-step latent fix with different damage directions")
        draw_figure(title, cols, [f"{names[i]}, {label(levels[i])}" for i in pick], args.tile).save(
            osp.join(out_dir, f"random_{task}.png"))

    with open(osp.join(out_dir, "random_strength.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(osp.join(out_dir, "random_strength.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print(f"saved {out_dir}/random_strength.json, .csv and random_<task>.png")


if __name__ == "__main__":
    main()
