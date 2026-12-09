"""
sweep of the restoration loop: damage types x strengths x noise schedules x
anchor weights, scored at intermediate passes.

for every batch of clean images: damage them, run the loop (SP^3, see
sphere_ir/restoration.py) once per (schedule, anchor weight), and score each
result and its intermediate passes (--eval_steps) with psnr, ssim and lpips
against the clean image. references scored alongside: the damaged input, the
clean image passed once through the model (the reconstruction ceiling) and,
for haze and exposure, the damage undone by formula with no model.

writes to <dev_dir>/inverse/<job_dir>/<run_name>/:
    args.json      the arguments of the run
    metrics.csv    one row per image, config and pass
    summary.csv    means per task, strength, config and pass
    summary.md     the same as a markdown table
    grids/         unlabeled image grids (first --num_grid images)

usage (single gpu, no torchrun):
    export HF_TOKEN_PATH=/path/to/hf/token  # dinov3 is a gated repo
    python 02_image_restoration/inverse/run_inverse.py --tasks deblur --levels 4 --schedules 10x6 \
        --mus 0 1000 --eval_steps 1 2 3 4 5 6 --run_name deblur_v2

schedules are strings: "30" one pass at 30 deg, "10x20" twenty passes at
10 deg, "60-15x4" four passes linearly from 60 down to 15 deg.
"""

import argparse
import csv
import json
import logging
import os
import os.path as osp
import sys
import time
from collections import defaultdict

import numpy as np
import torch

GROUP = osp.dirname(osp.dirname(osp.abspath(__file__)))  # 02_image_restoration: sphere_ir, baselines, splat
REPO = osp.dirname(GROUP)  # repository root: the shared sphere package and workspace/
sys.path[:0] = [GROUP, REPO]

from sphere_ir.data import load_images  # noqa: E402
from sphere_ir.degradations import Operator  # noqa: E402
from sphere_ir.figures import save_grid  # noqa: E402
from sphere_ir.metrics import Metrics  # noqa: E402
from sphere_ir.model import load_model, project  # noqa: E402
from sphere_ir.restoration import parse_schedule, restore  # noqa: E402
from sphere_ir.tasks import DAMAGES  # noqa: E402

logger = logging.getLogger("inverse")
DEFAULT_SCHEDULES = ["0", "10x20", "20x20", "30x20"]
REFERENCES = ["clean", "degraded", "clean-recon", "undo-no-model"]  # grid columns before the configs


def config_name(schedule, mu):
    """the column name of a (schedule, anchor weight) config, e.g. '10x5|mu=25'"""
    return f"{schedule}|mu={mu:g}"


def best_final_config(summary, task, level):
    """the config with the lowest mean lpips at its last scored pass, for one
    task and strength. summary maps (task, level, config, step) to lists"""
    final = {}
    for (t, lv, c, step), s in sorted(summary.items(), key=lambda kv: kv[0][3]):
        if (t, lv) == (task, level) and c != "clean-recon":
            final[c] = s  # later steps overwrite earlier ones
    best = min(final, key=lambda c: np.mean(final[c]["lpips"]))
    return best, final


def summary_rows(summary):
    """the means of every (task, level, config, step), sorted, as
    [task, level, config, step, n, psnr, ssim, lpips] rows"""
    rows = []
    for (task, level, col, step), s in sorted(summary.items(), key=lambda kv: kv[0]):
        m = {k: float(np.mean(v)) for k, v in s.items()}
        rows.append([task, level, col, step, len(s["psnr"]), m["psnr"], m["ssim"], m["lpips"]])
    return rows


def write_results(out_dir, rows, summary):
    """metrics.csv (per image), summary.csv and summary.md (means)"""
    with open(osp.join(out_dir, "metrics.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    lines = ["| task | level | config | step | PSNR ↑ | SSIM ↑ | LPIPS ↓ |",
             "| --- | --- | --- | --- | --- | --- | --- |"]
    with open(osp.join(out_dir, "summary.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["task", "level", "config", "step", "n", "psnr", "ssim", "lpips"])
        for task, level, col, step, n, p, s, lp in summary_rows(summary):
            w.writerow([task, level, col, step, n, f"{p:.3f}", f"{s:.4f}", f"{lp:.4f}"])
            lines.append(f"| {task} | {level:g} | {col} | {step} | {p:.2f} | {s:.3f} | {lp:.3f} |")
    with open(osp.join(out_dir, "summary.md"), "w") as f:
        f.write("\n".join(lines) + "\n")


def get_args(argv=None):
    """the command line, see the module docstring"""
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--dev_dir", default=osp.join(REPO, "workspace"))
    p.add_argument("--job_dir", default="sphere2-large-flowers-512px")
    p.add_argument("--ckpt_fname", default=None)
    p.add_argument("--data_dir", default=None, help="default: <dev_dir>/datasets/<dataset_name of cfg>")
    p.add_argument("--split", default="val")
    p.add_argument("--num_images", type=int, default=102)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--tasks", nargs="+", default=list(DAMAGES), choices=list(DAMAGES))
    p.add_argument("--levels", nargs="+", type=float, default=None,
                   help="strengths for every task in --tasks (default: each task's analysis strengths)")
    p.add_argument("--meas_noise", type=float, default=0.0,
                   help="extra gaussian measurement noise for every task but denoise")
    p.add_argument("--haze_map", choices=["uniform", "patchy"], default="patchy",
                   help="dehaze: one transmission everywhere, or a smooth random map")
    p.add_argument("--schedules", nargs="+", default=DEFAULT_SCHEDULES)
    p.add_argument("--mus", nargs="+", type=float, default=[0.0, 1.0],
                   help="anchor (data) weights; 0 = no anchor")
    p.add_argument("--init", choices=["y", "adjoint"], default="adjoint")
    p.add_argument("--label", choices=["null", "true"], default="null",
                   help="decoder class label: null (unconditional) or the true class")
    p.add_argument("--eval_steps", nargs="+", type=int, default=[1, 3, 5, 10, 20],
                   help="also score these intermediate passes")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--num_grid", type=int, default=6, help="images in the grids, 0 for none")
    p.add_argument("--grid_tile", type=int, default=256)
    p.add_argument("--grid_mode", choices=["crop", "resize"], default="crop")
    p.add_argument("--out_dir", default=None, help="default: <dev_dir>/inverse/<job_dir>/<run_name>")
    p.add_argument("--run_name", default=time.strftime("%Y%m%d-%H%M%S"))
    return p.parse_args(argv)


def main():
    """restore every (task, level) with every schedule and anchor weight, save results"""
    args = get_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    device = "cuda"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    out_dir = args.out_dir or osp.join(args.dev_dir, "inverse", args.job_dir, args.run_name)
    os.makedirs(osp.join(out_dir, "grids"), exist_ok=True)
    with open(osp.join(out_dir, "args.json"), "w") as f:
        json.dump(vars(args), f, indent=2)
    logger.info(f"writing to {out_dir}")

    model, cfg, ptdtype = load_model(args.dev_dir, args.job_dir, device, args.ckpt_fname)
    data_dir = args.data_dir or osp.join(args.dev_dir, "datasets", cfg.dataset_name)
    clean, labels, names = load_images(data_dir, args.split, args.num_images, cfg.image_size)
    logger.info(f"{len(names)} {args.split} images from {data_dir}")
    if args.label == "null":
        labels = torch.full_like(labels, model.num_classes)
    metrics = Metrics(device)

    configs = [(s, mu) for s in args.schedules for mu in args.mus]
    rows = []
    summary = defaultdict(lambda: defaultdict(list))  # (task, level, config, step) -> lists
    n_grid = min(args.num_grid, len(names))

    def record(task, level, col, step, xr, x, b0):
        """score one batch of results and add it to rows and summary"""
        psnr, ssim, lp = metrics(xr, x)
        for i in range(x.shape[0]):
            rows.append(dict(task=task, level=level, config=col, step=step, label=args.label,
                             image=names[b0 + i], psnr=float(psnr[i]), ssim=float(ssim[i]),
                             lpips=float(lp[i])))
        s = summary[(task, level, col, step)]
        s["psnr"] += psnr.tolist()
        s["ssim"] += ssim.tolist()
        s["lpips"] += lp.tolist()

    for task in args.tasks:
        for level in args.levels or DAMAGES[task].levels:
            op = Operator(task, level, cfg.image_size, device, args.meas_noise, args.haze_map)
            gen = torch.Generator().manual_seed(args.seed)
            grid_cols = defaultdict(list)
            t0 = time.time()

            for b0 in range(0, len(names), args.batch_size):
                x = clean[b0:b0 + args.batch_size].to(device)
                yb = labels[b0:b0 + args.batch_size].to(device)
                y = op.degrade(x, gen)
                in_grid = max(0, min(n_grid - b0, x.shape[0]))

                torch.manual_seed(args.seed * 100003 + b0)
                ceiling = project(model, x, yb, 0.0, ptdtype)
                outs = [("degraded", 0, y), ("clean-recon", 1, ceiling)]
                if op.undo(y) is not None:
                    outs.append(("undo-no-model", 1, op.undo(y)))
                for sched, mu in configs:
                    # same latent noise for every config of a batch
                    torch.manual_seed(args.seed * 100003 + b0)
                    angles = parse_schedule(sched)
                    xr, kept = restore(model, y, yb, angles, op, mu, args.init, ptdtype,
                                       keep_steps=set(args.eval_steps))
                    for step, xs in kept.items():
                        if step < len(angles):  # the last pass is recorded below
                            record(task, level, config_name(sched, mu), step, xs, x, b0)
                    outs.append((config_name(sched, mu), len(angles), xr))

                for col, step, xr in outs:
                    record(task, level, col, step, xr, x, b0)
                    grid_cols[col] += list(xr[:in_grid].cpu())
                grid_cols["clean"] += list(x[:in_grid].cpu())

            cols = [c for c in REFERENCES if c in grid_cols] + [config_name(s, mu) for s, mu in configs]
            tag = f"{task}_{level:g}"
            if n_grid > 0:
                save_grid([[grid_cols[c][i] for c in cols] for i in range(n_grid)],
                          osp.join(out_dir, "grids", f"{tag}.png"), args.grid_tile, args.grid_mode)
                with open(osp.join(out_dir, "grids", f"{tag}_columns.txt"), "w") as f:
                    f.write("\n".join(cols) + "\n")

            best, final = best_final_config(summary, task, level)
            deg, bst = final["degraded"], final[best]
            logger.info(f"{tag}: degraded psnr {np.mean(deg['psnr']):.2f} lpips {np.mean(deg['lpips']):.3f}"
                        f" | best-lpips {best}: psnr {np.mean(bst['psnr']):.2f}"
                        f" lpips {np.mean(bst['lpips']):.3f} ({time.time() - t0:.0f}s)")

    write_results(out_dir, rows, summary)
    logger.info(f"done: {osp.join(out_dir, 'summary.md')}")


if __name__ == "__main__":
    main()
