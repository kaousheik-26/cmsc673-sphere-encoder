"""
labeled comparison figure of the restoration loop with and without the anchor.

one row per validation image, one column per method, with psnr / lpips
against the clean image under every tile:
    clean, damaged, undo (no model, haze and exposure only)
    loop, k passes       encode -> noise -> decode, k times, no anchor
    anchored, k passes   the same loop with the anchor after each decode
for each k in --passes. the defaults (strength, anchor weight, passes) are
each damage type's figure setting in sphere_ir/tasks.py, which reproduce the
figures in the readme.

writes <dev_dir>/inverse/<job_dir>/figure_<task>_<level>_passes_<..>.png, or --out.

usage (~30 s each):
    python 02_image_restoration/inverse/make_figure.py --task deblur
    python 02_image_restoration/inverse/make_figure.py --task denoise --level 0.2 --passes 1 2 3
"""

import argparse
import os.path as osp
import sys

import torch

GROUP = osp.dirname(osp.dirname(osp.abspath(__file__)))  # 02_image_restoration: sphere_ir, baselines, splat
REPO = osp.dirname(GROUP)  # repository root: the shared sphere package and workspace/
sys.path[:0] = [GROUP, REPO]

from sphere_ir.data import load_images  # noqa: E402
from sphere_ir.degradations import Operator  # noqa: E402
from sphere_ir.figures import draw_figure  # noqa: E402
from sphere_ir.metrics import Metrics  # noqa: E402
from sphere_ir.model import load_model, null_labels  # noqa: E402
from sphere_ir.restoration import PASS_ANGLE, restore  # noqa: E402
from sphere_ir.tasks import DAMAGES  # noqa: E402


def plural(k):
    """'1 pass', '3 passes'"""
    return f"{k} pass{'es' if k > 1 else ''}"


def method_columns(damage, y, undone, loop, anchored, passes, weight):
    """the (label, images) columns after "Clean": degraded, undo if any, then the
    loop and the anchored loop at each number of passes"""
    methods = [("Degraded", y)]
    if undone is not None:
        methods.append((f"Undo {damage.undo_name}|(no model)", undone))
    methods += [(f"Loop, {plural(k)}|(no anchor)", loop[k]) for k in passes]
    methods += [(f"Anchored, {plural(k)}|(data weight {weight:g})", anchored[k]) for k in passes]
    return methods


def get_args(argv=None):
    """the command line, see the module docstring"""
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--task", choices=list(DAMAGES), required=True)
    p.add_argument("--dev_dir", default=osp.join(REPO, "workspace"))
    p.add_argument("--job_dir", default="sphere2-large-flowers-512px")
    p.add_argument("--split", default="val")
    p.add_argument("--num_images", type=int, default=10)
    p.add_argument("--image_offset", type=int, default=0,
                   help="skip this many images (pick other examples)")
    p.add_argument("--level", type=float, default=None,
                   help="strength (default: the task's figure setting)")
    p.add_argument("--mu", type=float, default=None,
                   help="anchor weight (default: the task's figure setting)")
    p.add_argument("--passes", nargs="+", type=int, default=None,
                   help="passes to show (default: the task's figure setting)")
    p.add_argument("--tile", type=int, default=384,
                   help="tile side in pixels (images are 512px, larger keeps more detail)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None,
                   help="default: <dev_dir>/inverse/<job_dir>/figure_<task>_<level>_passes_<..>.png")
    return p.parse_args(argv)


def main():
    """restore the example images and save the comparison figure"""
    args = get_args()
    damage = DAMAGES[args.task]
    level = damage.figure.level if args.level is None else args.level
    mu = damage.figure.weight if args.mu is None else args.mu
    passes = sorted(damage.figure.passes if args.passes is None else args.passes)

    device = "cuda"
    model, cfg, ptdtype = load_model(args.dev_dir, args.job_dir, device)
    data_dir = osp.join(args.dev_dir, "datasets", cfg.dataset_name)
    clean, _, names = load_images(data_dir, args.split, args.image_offset + args.num_images, cfg.image_size)
    clean, names = clean[args.image_offset:].to(device), names[args.image_offset:]
    null = null_labels(model, clean.shape[0], device)
    metrics = Metrics(device)

    op = Operator(args.task, level, cfg.image_size, device, damage.noise, "patchy")
    y = op.degrade(clean, torch.Generator().manual_seed(args.seed))

    def run(m):
        """{k: result after k passes} for every k in passes, at anchor weight m"""
        torch.manual_seed(args.seed)
        return restore(model, y, null, [PASS_ANGLE] * passes[-1], op, m, "adjoint", ptdtype,
                       keep_steps=set(passes))[1]

    cols = [("Clean", clean, None, None)]
    for label, imgs in method_columns(damage, y, op.undo(y), run(0.0), run(mu), passes, mu):
        psnr, _, lp = metrics(imgs, clean)
        cols.append((label, imgs, psnr, lp))

    out = args.out or osp.join(args.dev_dir, "inverse", args.job_dir,
                               f"figure_{args.task}_{level:g}_passes_{'-'.join(map(str, passes))}.png")
    draw_figure(damage.title(level), cols, names, args.tile).save(out)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
