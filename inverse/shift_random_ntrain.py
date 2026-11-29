"""
does the random-strength damage direction get better with more training
images?

the setup of shift_random.py (each validation image at its own random
strength, encode, subtract the direction once with alpha 1, decode), with the
random-strength direction averaged over more training images: 64 (as in
shift_random.py), 256, 1024, 4096 and all 7169. every training image keeps
its own random strength, and each larger set contains the smaller ones, so
the 64-image row reproduces shift_random.py.

writes random_ntrain.json to <dev_dir>/inverse/<job_dir>/latent/.

usage:
    python inverse/shift_random_ntrain.py
"""

import argparse
import json
import os.path as osp
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, osp.dirname(osp.abspath(__file__)))
import run_inverse as ri  # noqa: E402
from latent_analysis import TASKS, latent  # noqa: E402
from latent_shift import corrected, unit  # noqa: E402
from shift_direct import decode  # noqa: E402
from shift_random import LABEL, degrade_each, raw_latents, sample_levels, severity  # noqa: E402

NTRAIN = [64, 256, 1024, 4096]
CHUNK = 32  # every entry of NTRAIN is a multiple


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--tasks", nargs="+", default=list(TASKS), choices=list(TASKS))
    p.add_argument("--dev_dir", default=osp.join(ri.REPO, "workspace"))
    p.add_argument("--job_dir", default="sphere2-large-flowers-512px")
    p.add_argument("--num_val", type=int, default=96)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    device = "cuda"
    model, cfg, ptdtype = ri.load_model(args.dev_dir, args.job_dir, device)
    size = cfg.image_size
    data_dir = osp.join(args.dev_dir, "datasets", cfg.dataset_name)
    items = ri.pick_items(data_dir, "train", 10**9)
    total = len(items)
    checkpoints = [n for n in NTRAIN if n < total] + [total]

    # one pass over the training images: running sums of the shifts, saved as
    # directions at each checkpoint
    levels = {t: sample_levels(TASKS[t], total, args.seed + 1) for t in args.tasks}
    for t in args.tasks:  # same strengths as the 64 images of shift_random.py
        assert levels[t][:64] == sample_levels(TASKS[t], 64, args.seed + 1), t
    sums = {t: None for t in args.tasks}
    dirs = {t: {} for t in args.tasks}
    for start in range(0, total, CHUNK):
        x = ri.load_items(data_dir, items[start:start + CHUNK], size)[0].to(device)
        z_clean = latent(model, x, ptdtype)
        for t in args.tasks:
            y = degrade_each(t, TASKS[t], x, levels[t][start:start + len(x)], size, device,
                             args.seed + 1, offset=start)
            s = (unit(raw_latents(model, y, ptdtype)) - z_clean).double().sum(0, keepdim=True)
            sums[t] = s if sums[t] is None else sums[t] + s
        end = start + len(x)
        if end in checkpoints:
            for t in args.tasks:
                dirs[t][end] = (sums[t] / end).float()
            print(f"directions from {end} training images", flush=True)

    val = ri.load_images(data_dir, "val", args.num_val, size)[0].to(device)
    metrics = ri.Metrics(device)
    out = {}
    for t in args.tasks:
        spec, label = TASKS[t], LABEL[t]
        lv = sample_levels(spec, len(val), args.seed)  # same images as shift_random.py
        z_val = raw_latents(model, degrade_each(t, spec, val, lv, size, device, args.seed), ptdtype)
        order = sorted(range(len(val)), key=lambda i: severity(t, lv[i]))
        thirds = [order[k * len(order) // 3:(k + 1) * len(order) // 3] for k in range(3)]
        groups = {"all": order, "mild": thirds[0], "medium": thirds[1], "heavy": thirds[2]}

        res = {}
        for n in [0] + checkpoints:  # 0: no fix
            z = z_val if n == 0 else corrected(z_val, dirs[t][n], 1.0)
            ps, lp = [], []
            for b in range(0, len(z), 8):
                m = min(8, len(z) - b)
                x = decode(model, z[b:b + m], torch.full((m,), model.num_classes, device=device), ptdtype)
                r = metrics(x, val[b:b + m])
                ps.append(r[0])
                lp.append(r[2])
            ps, lp = torch.cat(ps), torch.cat(lp)
            res[str(n)] = {g: {"psnr": ps[ix].mean().item(), "lpips": lp[ix].mean().item()}
                           for g, ix in groups.items()}
            if n:  # how much the direction still changes
                res[str(n)]["cos_to_all"] = F.cosine_similarity(
                    dirs[t][n].flatten()[None], dirs[t][total].flatten()[None]).item()
        out[t] = {"name": spec["name"], "num_train": checkpoints,
                  "strength": {g: [label(lv[ix[0]]), label(lv[ix[-1]])] for g, ix in groups.items() if g != "all"},
                  "val": res}
        print(f"== {spec['name']}", flush=True)
        for n in [0] + checkpoints:
            r = res[str(n)]
            print(f"   {'no fix' if n == 0 else f'{n} train':10s} " + " | ".join(
                f"{g} {r[g]['psnr']:.2f}/{r[g]['lpips']:.3f}" for g in ["all", "mild", "medium", "heavy"])
                + (f" | cos to all {r['cos_to_all']:.3f}" if n else ""), flush=True)

    path = osp.join(args.dev_dir, "inverse", args.job_dir, "latent", "random_ntrain.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    print(f"saved {path}")


if __name__ == "__main__":
    main()
