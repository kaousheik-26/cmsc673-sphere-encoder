"""
the one-step latent fix: damaged image -> encode -> subtract the damage
direction -> decode. no latent noise, no anchor, no further passes.

for each damage type at its heaviest strength:
    d      the mean shift between damaged and clean latents (unit norm) over
           64 train images
    alpha  picked by lpips on 32 other train images
    score  32 validation images, decoded with and without the subtraction
figure: 4 validation images, the damaged input and the result for every
damage type.

writes direct_summary.json and direct_fix.png to <dev_dir>/inverse/<job_dir>/latent/.

usage:
    python 02_image_restoration/inverse/shift_direct.py
"""

import argparse
import json
import os.path as osp
import sys

import torch

GROUP = osp.dirname(osp.dirname(osp.abspath(__file__)))  # 02_image_restoration: sphere_ir, baselines, splat
REPO = osp.dirname(GROUP)  # repository root: the shared sphere package and workspace/
sys.path[:0] = [GROUP, REPO]

from sphere_ir.data import load_images  # noqa: E402
from sphere_ir.degradations import Operator  # noqa: E402
from sphere_ir.figures import draw_figure  # noqa: E402
from sphere_ir.latents import ALPHA_GRID, corrected, mean_shift  # noqa: E402
from sphere_ir.metrics import Metrics  # noqa: E402
from sphere_ir.model import decode, load_model, null_labels  # noqa: E402
from sphere_ir.restoration import encode_damaged  # noqa: E402
from sphere_ir.tasks import DAMAGES, STUDIED, heaviest  # noqa: E402

EXAMPLES = [0, 2, 4, 5]  # images of the first validation batch shown


def mean_scores(model, ptdtype, metrics, null, z_raw, clean):
    """decode z_raw (no added noise) in batches of 8 and score against clean.
    returns ({"psnr", "lpips"} means, the decoded images)"""
    ps, lp, out = [], [], []
    for b in range(0, clean.shape[0], 8):
        x = decode(model, z_raw[b:b + 8], null, ptdtype)
        m = metrics(x, clean[b:b + 8])
        ps.append(m[0])
        lp.append(m[2])
        out.append(x)
    return {"psnr": torch.cat(ps).mean().item(), "lpips": torch.cat(lp).mean().item()}, torch.cat(out)


def main():
    """learn each damage's direction on train images, score the fix on val images"""
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--dev_dir", default=osp.join(REPO, "workspace"))
    p.add_argument("--job_dir", default="sphere2-large-flowers-512px")
    p.add_argument("--tile", type=int, default=320)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    device = "cuda"
    model, cfg, ptdtype = load_model(args.dev_dir, args.job_dir, device)
    data_dir = osp.join(args.dev_dir, "datasets", cfg.dataset_name)
    train, _, _ = load_images(data_dir, "train", 96, cfg.image_size)
    train, select = train[:64].to(device), train[64:].to(device)
    val, _, names = load_images(data_dir, "val", 32, cfg.image_size)
    val = val.to(device)
    null = null_labels(model, 8, device)
    metrics = Metrics(device)
    idx = torch.tensor(EXAMPLES, device=device)

    summary, cols = {}, [("Clean", val[idx], None, None)]
    for task in STUDIED:
        damage, level = DAMAGES[task], heaviest(task)
        op = Operator(task, level, cfg.image_size, device, damage.noise, "patchy")
        tr = encode_damaged(model, ptdtype, train, op, args.seed + 1, encode="damaged")
        d = mean_shift(tr["z_in"], tr["z_clean"])
        se = encode_damaged(model, ptdtype, select, op, args.seed + 2, encode="damaged")
        sel = {a: mean_scores(model, ptdtype, metrics, null, corrected(se["z_in"], d, a), select)[0]["lpips"]
               for a in ALPHA_GRID}
        alpha = min(sel, key=sel.get)

        va = encode_damaged(model, ptdtype, val, op, args.seed, encode="damaged")
        y = va["y"]
        without, _ = mean_scores(model, ptdtype, metrics, null, va["z_in"], val)
        z_fixed = corrected(va["z_in"], d, alpha)
        with_fix, x_fix = mean_scores(model, ptdtype, metrics, null, z_fixed, val)
        deg = metrics(y, val)
        summary[task] = {"level": level, "alpha": alpha,
                         "damaged": {"psnr": deg[0].mean().item(), "lpips": deg[2].mean().item()},
                         "decode_without_subtraction": without, "decode_with_subtraction": with_fix}
        print(f"{task} {level:g}: alpha {alpha:g} | damaged {summary[task]['damaged']['psnr']:.2f}/"
              f"{summary[task]['damaged']['lpips']:.3f}"
              f" | without {without['psnr']:.2f}/{without['lpips']:.3f}"
              f" | with {with_fix['psnr']:.2f}/{with_fix['lpips']:.3f}", flush=True)

        name = f"{damage.name} {damage.label(level)}"
        for label, imgs in [(f"{name}|damaged", y), (f"{name}|result", x_fix)]:
            psnr, _, lp = metrics(imgs[idx], val[idx])
            cols.append((label, imgs[idx], psnr, lp))

    out_dir = osp.join(args.dev_dir, "inverse", args.job_dir, "latent")
    with open(osp.join(out_dir, "direct_summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    title = "Encode the damaged image, subtract the damage direction once, decode"
    out = osp.join(out_dir, "direct_fix.png")
    draw_figure(title, cols, [names[i] for i in EXAMPLES], args.tile).save(out)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
