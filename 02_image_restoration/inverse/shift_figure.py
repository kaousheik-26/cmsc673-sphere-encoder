"""
figure: the restoration loop with and without subtracting the damage
direction in its first pass.

for one damage type at its heaviest strength, one row per example image and a
pair of columns per method, uncorrected then corrected: one plain pass, one
anchored pass, and the recommended loop (sphere_ir/tasks.py). the damage
direction is re-estimated from the same 64 train images as latent_shift.py,
and alpha is read from its shift_summary.json. the images are the first
validation batch, degraded with the same draws, so every tile matches
latent_shift.py.

writes shift_<task>.png to <dev_dir>/inverse/<job_dir>/latent/.

usage (after latent_shift.py):
    python 02_image_restoration/inverse/shift_figure.py --task deblur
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
from sphere_ir.latents import corrected, mean_shift  # noqa: E402
from sphere_ir.metrics import Metrics  # noqa: E402
from sphere_ir.model import encode_raw, load_model, null_labels  # noqa: E402
from sphere_ir.restoration import encode_damaged, restore_from_latent  # noqa: E402
from sphere_ir.tasks import DAMAGES, STUDIED, heaviest  # noqa: E402

EXAMPLES = [0, 2, 4, 5]  # rows: images of the first validation batch


def method_list(damage):
    """(column label, anchor weight, passes) of the methods shown: one plain
    pass, then one anchored pass and the recommended loop where they differ"""
    mu, passes = damage.anchor_weight, damage.passes
    methods = [("One pass|(no anchor)", 0.0, 1)]
    if mu:
        methods.append(("One anchored pass", mu, 1))
    if passes > 1:
        methods.append((f"Recommended|({passes} anchored passes)", mu, passes))
    return methods


def main():
    """decode the fixed latents of the example images and save the figure"""
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--task", choices=list(STUDIED), required=True)
    p.add_argument("--dev_dir", default=osp.join(REPO, "workspace"))
    p.add_argument("--job_dir", default="sphere2-large-flowers-512px")
    p.add_argument("--num_train", type=int, default=64)
    p.add_argument("--tile", type=int, default=384)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    device = "cuda"
    damage, level = DAMAGES[args.task], heaviest(args.task)
    out_dir = osp.join(args.dev_dir, "inverse", args.job_dir, "latent")
    with open(osp.join(out_dir, "shift_summary.json")) as f:
        row = next(r for r in json.load(f)[args.task]["levels"] if r["level"] == level)
    alpha = row["alpha"]

    model, cfg, ptdtype = load_model(args.dev_dir, args.job_dir, device)
    data_dir = osp.join(args.dev_dir, "datasets", cfg.dataset_name)
    train, _, _ = load_images(data_dir, "train", args.num_train, cfg.image_size)
    val, _, names = load_images(data_dir, "val", 8, cfg.image_size)
    train, val = train.to(device), val.to(device)
    null = null_labels(model, 8, device)
    metrics = Metrics(device)

    op = Operator(args.task, level, cfg.image_size, device, damage.noise, "patchy")
    tr = encode_damaged(model, ptdtype, train, op, args.seed + 1)
    d = mean_shift(tr["z_in"], tr["z_clean"])
    y = op.degrade(val, torch.Generator().manual_seed(args.seed))  # same draws as latent_shift.py
    z = encode_raw(model, op.init(y, "adjoint"), ptdtype)
    zc = corrected(z, d, alpha)

    def run(z_first, mu, passes):
        """the loop from latent z_first, seeded like latent_shift.py's first batch"""
        torch.manual_seed(args.seed * 100003)
        return restore_from_latent(model, z_first, y, null, op, mu, passes, ptdtype)

    methods = [("Damaged", y)]
    for label, mu, passes in method_list(damage):
        head = label.partition("|")[0]
        methods.append((label, run(z, mu, passes)))
        methods.append((f"{head}|+ correction", run(zc, mu, passes)))

    idx = torch.tensor(EXAMPLES, device=device)
    cols = [("Clean", val[idx], None, None)]
    for label, imgs in methods:
        psnr, _, lp = metrics(imgs[idx], val[idx])
        cols.append((label, imgs[idx], psnr, lp))

    title = (f"{damage.name} ({damage.label(level)}): restoring with and without subtracting "
             f"the damage direction (alpha {alpha:g})")
    out = osp.join(out_dir, f"shift_{args.task}.png")
    draw_figure(title, cols, [names[i] for i in EXAMPLES], args.tile).save(out)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
