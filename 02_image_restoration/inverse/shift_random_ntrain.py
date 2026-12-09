"""
does the random-strength damage direction get better with more training
images?

the setup of shift_random.py (each validation image at its own random
strength, encode, subtract the direction once with alpha 1, decode), with the
random-strength direction averaged over more training images: 64 (as in
shift_random.py), 256, 1024, 4096 and all 7169. every training image keeps
its own random strength, and each larger set contains the smaller ones, so
the 64-image row reproduces shift_random.py.

writes random_ntrain.json and random_ntrain_best.png (with the direction from
all training images, the --best validation images per damage type whose
lpips drops most against no fix) to <dev_dir>/inverse/<job_dir>/latent/.

usage:
    python 02_image_restoration/inverse/shift_random_ntrain.py
"""

import argparse
import json
import os.path as osp
import sys

import torch
import torch.nn.functional as F

GROUP = osp.dirname(osp.dirname(osp.abspath(__file__)))  # 02_image_restoration: sphere_ir, baselines, splat
REPO = osp.dirname(GROUP)  # repository root: the shared sphere package and workspace/
sys.path[:0] = [GROUP, REPO]

from sphere_ir.data import load_images, load_items, pick_items  # noqa: E402
from sphere_ir.degradations import degrade_each, random_levels  # noqa: E402
from sphere_ir.figures import draw_figure  # noqa: E402
from sphere_ir.latents import corrected, unit  # noqa: E402
from sphere_ir.metrics import Metrics  # noqa: E402
from sphere_ir.model import batched, decode, encode_raw, latent, load_model, null_labels  # noqa: E402
from sphere_ir.tasks import DAMAGES, STUDIED, strength_groups  # noqa: E402

NTRAIN = [64, 256, 1024, 4096]
CHUNK = 32  # every entry of NTRAIN is a multiple


def checkpoints_for(total):
    """the training set sizes reported: those of NTRAIN below total, then total"""
    return [n for n in NTRAIN if n < total] + [total]


def main():
    """one pass over all training images building every direction, then the
    fix on the validation images with each"""
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--tasks", nargs="+", default=list(STUDIED), choices=list(STUDIED))
    p.add_argument("--dev_dir", default=osp.join(REPO, "workspace"))
    p.add_argument("--job_dir", default="sphere2-large-flowers-512px")
    p.add_argument("--num_val", type=int, default=96)
    p.add_argument("--best", type=int, default=2, help="figure rows per damage type")
    p.add_argument("--tile", type=int, default=320)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    device = "cuda"
    model, cfg, ptdtype = load_model(args.dev_dir, args.job_dir, device)
    size = cfg.image_size
    data_dir = osp.join(args.dev_dir, "datasets", cfg.dataset_name)
    items = pick_items(data_dir, "train", 10**9)  # every training image
    total = len(items)
    checkpoints = checkpoints_for(total)
    encode = lambda x: encode_raw(model, x, ptdtype)  # noqa: E731

    # one pass over the training images: running sums of the shifts, saved as
    # directions at each checkpoint
    levels = {t: random_levels(t, total, args.seed + 1) for t in args.tasks}
    for t in args.tasks:  # same strengths as the 64 images of shift_random.py
        assert levels[t][:64] == random_levels(t, 64, args.seed + 1), t
    sums = {t: None for t in args.tasks}
    dirs = {t: {} for t in args.tasks}
    for start in range(0, total, CHUNK):
        x = load_items(data_dir, items[start:start + CHUNK], size)[0].to(device)
        z_clean = latent(model, x, ptdtype)
        for t in args.tasks:
            y = degrade_each(t, x, levels[t][start:start + len(x)], size, device, DAMAGES[t].noise,
                             args.seed + 1, offset=start)
            # sum in double precision so 7169 images add up exactly enough
            s = (unit(batched(encode, y, bs=16)) - z_clean).double().sum(0, keepdim=True)
            sums[t] = s if sums[t] is None else sums[t] + s
        end = start + len(x)
        if end in checkpoints:
            for t in args.tasks:
                dirs[t][end] = (sums[t] / end).float()
            print(f"directions from {end} training images", flush=True)

    val, _, names = load_images(data_dir, "val", args.num_val, size)
    val = val.to(device)
    metrics = Metrics(device)
    out = {}
    fig = {k: [] for k in ["clean", "damaged", "none", "fix", "names"]}
    for t in args.tasks:
        damage, label = DAMAGES[t], DAMAGES[t].label_fine
        lv = random_levels(t, len(val), args.seed)  # same images as shift_random.py
        y_val = degrade_each(t, val, lv, size, device, damage.noise, args.seed)
        z_val = batched(encode, y_val, bs=16)
        groups = strength_groups(t, lv)

        res, kept = {}, {}
        for n in [0] + checkpoints:  # 0: no fix
            z = z_val if n == 0 else corrected(z_val, dirs[t][n], 1.0)
            ps, lp, xs = [], [], []
            for b in range(0, len(z), 8):
                m = min(8, len(z) - b)
                x = decode(model, z[b:b + m], null_labels(model, m, device), ptdtype)
                r = metrics(x, val[b:b + m])
                ps.append(r[0])
                lp.append(r[2])
                if n in (0, total):
                    xs.append(x.cpu())
            ps, lp = torch.cat(ps), torch.cat(lp)
            if n in (0, total):
                kept[n] = (torch.cat(xs), lp)
            res[str(n)] = {g: {"psnr": ps[ix].mean().item(), "lpips": lp[ix].mean().item()}
                           for g, ix in groups.items()}
            if n:  # how much the direction still changes
                res[str(n)]["cos_to_all"] = F.cosine_similarity(
                    dirs[t][n].flatten()[None], dirs[t][total].flatten()[None]).item()
        # the images the all-image direction improves most
        gain = kept[0][1] - kept[total][1]
        top = gain.topk(args.best).indices.tolist()
        fig["clean"] += [val[i].cpu() for i in top]
        fig["damaged"] += [y_val[i].cpu() for i in top]
        fig["none"] += [kept[0][0][i] for i in top]
        fig["fix"] += [kept[total][0][i] for i in top]
        fig["names"] += [f"{damage.name} {label(lv[i])}, {names[i]}" for i in top]
        out[t] = {"name": damage.name, "num_train": checkpoints,
                  "strength": {g: [label(lv[ix[0]]), label(lv[ix[-1]])]
                               for g, ix in groups.items() if g != "all"},
                  "best": [{"image": names[i], "strength": label(lv[i]), "lpips_gain": gain[i].item()}
                           for i in top],
                  "val": res}
        print(f"== {damage.name}", flush=True)
        for n in [0] + checkpoints:
            r = res[str(n)]
            print(f"   {'no fix' if n == 0 else f'{n} train':10s} " + " | ".join(
                f"{g} {r[g]['psnr']:.2f}/{r[g]['lpips']:.3f}" for g in ["all", "mild", "medium", "heavy"])
                + (f" | cos to all {r['cos_to_all']:.3f}" if n else ""), flush=True)

    out_dir = osp.join(args.dev_dir, "inverse", args.job_dir, "latent")
    with open(osp.join(out_dir, "random_ntrain.json"), "w") as f:
        json.dump(out, f, indent=1)

    cols = [("Clean", torch.stack(fig["clean"]), None, None)]
    for key, head in [("damaged", "Damaged|(random strength)"), ("none", "No fix|(encode, decode)"),
                      ("fix", f"Fix|(direction from {total:,} images)")]:
        imgs = torch.stack(fig[key])
        psnr, _, lp = metrics(imgs.to(device), cols[0][1].to(device))
        cols.append((head, imgs, psnr, lp))
    title = f"One-step fix, direction from all {total:,} training images: the images it improves most"
    draw_figure(title, cols, fig["names"], args.tile).save(osp.join(out_dir, "random_ntrain_best.png"))
    print(f"saved {out_dir}/random_ntrain.json and random_ntrain_best.png")


if __name__ == "__main__":
    main()
