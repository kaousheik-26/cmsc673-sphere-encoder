"""
compare our two sphere-encoder methods with all-in-one restoration models
(PromptIR, DA-CLIP, InstructIR), all at 256px on the same flowers-102
validation images.

each damage type at a mild and a heavy strength: blur std 2 and 6px (half the
512px sizes), noise std 0.2 and 0.5, patchy haze 30% and 10% (+ noise 0.02),
too bright x2 and x4 (+ noise 0.01). methods:
    loop        our anchored restoration loop (the task's anchor weight)
    one-step    our one-step latent fix: the random-strength direction (64
                train images at random strengths) subtracted once, alpha 1
    undo        the known damage reversed by formula, no model (haze, too
                bright)
    promptir    PromptIR, official all-in-one checkpoint. blind
    daclip      DA-CLIP, universal IR-SDE model, 100 steps. blind
    instructir  InstructIR, told the damage in a sentence

loop knows the exact damage (strength, blur kernel, haze map). one-step and
instructir know only the damage type. promptir and daclip know nothing.

writes metrics.csv (per image), summary.json and fig_<task>.png (heavy
strength, 4 images) to <out>/.

usage:
    python 02_image_restoration/baselines/compare.py
    python 02_image_restoration/baselines/compare.py --num_images 8 --out workspace/baselines/smoke   # quick check
"""

import argparse
import csv
import json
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

from baselines.wrappers import DACLIP, InstructIR, PromptIR  # noqa: E402
from sphere_ir.data import load_images  # noqa: E402
from sphere_ir.degradations import Operator, degrade_each, sample_levels  # noqa: E402
from sphere_ir.figures import draw_figure  # noqa: E402
from sphere_ir.latents import mean_shift  # noqa: E402
from sphere_ir.metrics import Metrics  # noqa: E402
from sphere_ir.model import batched, encode_raw, latent, load_model, null_labels  # noqa: E402
from sphere_ir.restoration import PASS_ANGLE, one_step_fix, restore  # noqa: E402
from sphere_ir.tasks import DAMAGES, STUDIED  # noqa: E402

# the 256px setting of each damage type: strengths (mild, heavy), the range the
# one-step direction is built from, loop passes and InstructIR's instruction.
# noise and anchor weight come from sphere_ir/tasks.py
SETTINGS = {
    "deblur": dict(levels=(2.0, 6.0), random=(1.0, 6.0), passes=5,
                   prompt="Please remove the blur from this photo"),
    "denoise": dict(levels=(0.2, 0.5), random=(0.1, 0.5), passes=1,
                    prompt="Please remove the noise from this photo"),
    "dehaze": dict(levels=(0.3, 0.1), random=(0.1, 0.5), passes=3,
                   prompt="Please remove the haze from this photo"),
    "overexpose": dict(levels=(2.0, 4.0), random=(1.5, 4.0), passes=2,
                       prompt="This photo is overexposed and too bright, please fix the exposure"),
}
METHODS = ["loop", "one-step", "undo", "promptir", "daclip", "instructir"]
# figure column titles ("|" breaks the line)
LABELS = {"degraded": "Damaged", "undo": "Undo|(no model)", "loop": "Ours: anchored loop",
          "one-step": "Ours: one-step fix", "promptir": "PromptIR", "daclip": "DA-CLIP",
          "instructir": "InstructIR"}
EXAMPLES = [0, 2, 4, 5]  # figure rows: images of the first validation batch


def strength_text(task, level):
    """a strength as printed and shown in figure titles, e.g. 'std 0.5', '6px'"""
    return ("std " if task == "denoise" else "") + DAMAGES[task].label(level)


def summarize(rows, nfe, timing, routed):
    """the per-image rows averaged per task, strength and method, with the
    cost of each method"""
    agg = defaultdict(list)
    for r in rows:
        agg[(r["task"], r["level"], r["method"])].append(r)
    summary = {"nfe": nfe, "seconds_per_image": {k: float(np.mean(v)) for k, v in timing.items()},
               "instructir_routed_to": routed, "results": {}}
    for (task, level, method), rs in agg.items():
        summary["results"].setdefault(task, {}).setdefault(str(level), {})[method] = {
            k: float(np.mean([r[k] for r in rs])) for k in ("psnr", "ssim", "lpips")} | {"n": len(rs)}
    return summary


def get_args(argv=None):
    """the command line, see the module docstring"""
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--tasks", nargs="+", default=list(STUDIED), choices=list(STUDIED))
    p.add_argument("--dev_dir", default=osp.join(REPO, "workspace"))
    p.add_argument("--job_dir", default="sphere2-large-flowers-256px")
    p.add_argument("--baselines_dir", default=osp.join(REPO, "workspace/baselines"))
    p.add_argument("--num_images", type=int, default=32)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=osp.join(REPO, "workspace/baselines/results"))
    return p.parse_args(argv)


def main():
    """run every method on every studied damage, write summary.json, metrics.csv and figures"""
    args = get_args()
    os.makedirs(args.out, exist_ok=True)

    device = "cuda"
    model, cfg, ptdtype = load_model(args.dev_dir, args.job_dir, device)
    size = cfg.image_size
    data_dir = osp.join(args.dev_dir, "datasets", cfg.dataset_name)
    val, _, names = load_images(data_dir, "val", args.num_images, size)
    val = val.to(device)
    train = load_images(data_dir, "train", 64, size)[0].to(device)
    z_train = latent(model, train, ptdtype)
    metrics = Metrics(device)
    promptir = PromptIR(osp.join(args.baselines_dir, "PromptIR"), device)
    daclip = DACLIP(osp.join(args.baselines_dir, "daclip-uir"), device)
    iir = InstructIR(osp.join(args.baselines_dir, "InstructIR"), device)
    nfe = {"loop": {t: SETTINGS[t]["passes"] for t in args.tasks}, "one-step": 1, "undo": 0,
           "promptir": 1, "daclip": daclip.sde.T, "instructir": 1}

    rows, timing, routed, figs = [], defaultdict(list), {}, {}
    for task in args.tasks:
        damage, setting = DAMAGES[task], SETTINGS[task]
        # random-strength direction for the one-step fix
        lv = sample_levels(*setting["random"], 64, args.seed + 1)
        yd = degrade_each(task, train, lv, size, device, damage.noise, args.seed + 1)
        d = mean_shift(batched(lambda x: encode_raw(model, x, ptdtype), yd, bs=16), z_train)

        for level in setting["levels"]:
            op = Operator(task, level, size, device, damage.noise, "patchy")
            gen = torch.Generator().manual_seed(args.seed)
            for b in range(0, len(val), 8):
                x = val[b:b + 8]
                y = op.degrade(x, gen)
                n = len(x)
                null = null_labels(model, n, device)
                out = {"degraded": y}

                def run(name, fn):
                    """time fn() per image and keep its result under name"""
                    torch.cuda.synchronize()
                    t0 = time.time()
                    with torch.no_grad():
                        res = fn()
                    torch.cuda.synchronize()
                    if res is not None:
                        out[name] = res
                        timing[name].append((time.time() - t0) / n)

                def instruct():
                    """InstructIR, recording which task it read from the prompt"""
                    img, routed[task] = iir(y, setting["prompt"])
                    return img

                torch.manual_seed(args.seed * 100003 + b)
                run("loop", lambda: restore(model, y, null, [PASS_ANGLE] * setting["passes"], op,
                                            damage.anchor_weight, "adjoint", ptdtype)[0])
                run("one-step", lambda: one_step_fix(model, y, d, null, ptdtype))
                run("undo", lambda: op.undo(y))
                run("promptir", lambda: promptir(y))
                torch.manual_seed(args.seed * 100003 + b)
                run("daclip", lambda: daclip(y))
                run("instructir", instruct)

                for name, img in out.items():
                    psnr, ssim, lp = metrics(img, x)
                    for i in range(n):
                        rows.append(dict(task=task, level=level, method=name, image=names[b + i],
                                         psnr=round(float(psnr[i]), 3), ssim=round(float(ssim[i]), 4),
                                         lpips=round(float(lp[i]), 4)))
                if level == setting["levels"][-1] and b == 0:
                    figs[task] = {k: v.detach().cpu() for k, v in out.items()} | {"clean": x.cpu()}
            print(f"{task} {strength_text(task, level)} done", flush=True)

    summary = summarize(rows, nfe, timing, routed)
    with open(osp.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    with open(osp.join(args.out, "metrics.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    for task in args.tasks:
        r = summary["results"][task]
        print(f"== {DAMAGES[task].name} (InstructIR read the prompt as: {routed[task]})")
        for level in SETTINGS[task]["levels"]:
            print(f"   {strength_text(task, level):8s} " + " | ".join(
                f"{m} {r[str(level)][m]['psnr']:.2f}/{r[str(level)][m]['lpips']:.3f}"
                for m in ["degraded"] + METHODS if m in r[str(level)]))
    print("seconds per image: " + ", ".join(f"{k} {v:.3f}" for k, v in summary["seconds_per_image"].items()))

    # figures at the heaviest strength
    for task, f in figs.items():
        idx = torch.tensor(EXAMPLES)
        cols = [("Clean", f["clean"][idx], None, None)]
        for k in ["degraded", "undo", "loop", "one-step", "promptir", "daclip", "instructir"]:
            if k in f:
                psnr, _, lp = metrics(f[k][idx].to(device), f["clean"][idx].to(device))
                cols.append((LABELS[k], f[k][idx], psnr, lp))
        heavy = strength_text(task, SETTINGS[task]["levels"][-1])
        title = f"{DAMAGES[task].name} ({heavy}), 256px: ours vs PromptIR, DA-CLIP and InstructIR"
        fig = draw_figure(title, cols, [names[i] for i in EXAMPLES], 256)
        fig.save(osp.join(args.out, f"fig_{task}.png"))
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
