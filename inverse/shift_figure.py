"""
figure: restoration with and without subtracting the damage direction.

for one damage type at its heaviest strength, one row per example image and a
pair of columns per method, uncorrected then corrected: one plain pass, one
anchored pass, and the recommended pipeline (readme). the damage direction is
re-estimated from the same 64 train images as latent_shift.py, and alpha is
read from its shift_summary.json. the images are the first validation batch,
degraded with the same draws, so every tile matches latent_shift.py.

usage:
    python inverse/shift_figure.py --task deblur
"""

import argparse
import json
import os.path as osp
import sys

import torch

sys.path.insert(0, osp.dirname(osp.abspath(__file__)))
import run_inverse as ri  # noqa: E402
from latent_analysis import TASKS  # noqa: E402
from latent_shift import ANGLE, corrected, damaged_latents, encode_raw, one_pass, unit  # noqa: E402
from make_figure import draw_figure  # noqa: E402

EXAMPLES = [0, 2, 4, 5]  # rows: images of the first validation batch


@torch.no_grad()
def run(model, ptdtype, null, z_raw, y, op, mu, passes, seed):
    """`passes` passes, anchored when mu > 0, the first pass decoding z_raw"""
    torch.manual_seed(seed * 100003)
    x = one_pass(model, z_raw, null, ptdtype)
    for k in range(passes):
        if k > 0:
            x = ri.project(model, x, null, ANGLE, ptdtype)
        if mu > 0:
            x = op.prox(x, y, mu).clamp(0, 1)
    return x


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--task", choices=list(TASKS), required=True)
    p.add_argument("--dev_dir", default=osp.join(ri.REPO, "workspace"))
    p.add_argument("--job_dir", default="sphere2-large-flowers-512px")
    p.add_argument("--num_train", type=int, default=64)
    p.add_argument("--tile", type=int, default=384)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    device = "cuda"
    spec = TASKS[args.task]
    level = spec["levels"][-1]
    out_dir = osp.join(args.dev_dir, "inverse", args.job_dir, "latent")
    with open(osp.join(out_dir, "shift_summary.json")) as f:
        row = next(r for r in json.load(f)[args.task]["levels"] if r["level"] == level)
    alpha = row["alpha"]

    model, cfg, ptdtype = ri.load_model(args.dev_dir, args.job_dir, device)
    data_dir = osp.join(args.dev_dir, "datasets", cfg.dataset_name)
    train, _, _ = ri.load_images(data_dir, "train", args.num_train, cfg.image_size)
    val, _, names = ri.load_images(data_dir, "val", 8, cfg.image_size)
    train, val = train.to(device), val.to(device)
    null = torch.full((8,), model.num_classes, device=device)
    metrics = ri.Metrics(device)

    op = ri.Operator(args.task, level, cfg.image_size, device, spec["noise"], "patchy")
    tr = damaged_latents(model, ptdtype, train, op, args.seed + 1)
    d = (unit(tr["z_in"]) - tr["z_clean"]).mean(0, keepdim=True)
    gen = torch.Generator().manual_seed(args.seed)  # same draws as latent_shift.py
    y = op.degrade(val, gen)
    z = encode_raw(model, op.init(y, "adjoint"), ptdtype)
    zc = corrected(z, d, alpha)

    mu, passes = float(spec["mu"]), spec["passes"]
    methods = [("Damaged", y)]
    pairs = [("One pass|(no anchor)", 0.0, 1)]
    if mu:
        pairs.append(("One anchored pass", mu, 1))
    if passes > 1:
        pairs.append((f"Recommended|({passes} anchored passes)", mu, passes))
    for label, m, k in pairs:
        head, _, tail = label.partition("|")
        methods.append((label, run(model, ptdtype, null, z, y, op, m, k, args.seed)))
        methods.append((f"{head}|+ correction", run(model, ptdtype, null, zc, y, op, m, k, args.seed)))

    idx = torch.tensor(EXAMPLES, device=device)
    cols = [("Clean", val[idx], None, None)]
    for label, imgs in methods:
        psnr, _, lp = metrics(imgs[idx], val[idx])
        cols.append((label, imgs[idx], psnr, lp))

    strength = spec["fmt"](level)
    title = (f"{spec['name']} ({strength}): restoring with and without subtracting "
             f"the damage direction (alpha {alpha:g})")
    out = osp.join(out_dir, f"shift_{args.task}.png")
    draw_figure(title, cols, [names[i] for i in EXAMPLES], args.tile).save(out)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
