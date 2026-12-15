"""
go/no-go check: do gaussian-splat render artifacts shift the sphere
encoder's latent in a direction shared across scenes?

for every (test-view render, real photo) pair from splat/train_sparse.py, at
each number of training views, with the imagenet 512px model:
    angle        between the render's latent and the photo's
    consistency  cosine between one image's shift (render minus photo, unit
                 latents) and the mean shift of other images:
                   cross-scene   images of the other scenes (the go/no-go
                                 number, since views of one scene share
                                 their artifacts)
                   same-scene    the other views of the same scene
    references   the same numbers for blur, noise and haze applied to the
                 same photos, and the photos through the model unchanged
    fix preview  encode the render, subtract the mean shift of the other
                 scenes once (alpha 1), decode. psnr / lpips against the photo.
                 also a residual version: the render plus (decode of the
                 fixed latent minus decode of the unfixed one)

images are center-cropped and resized to 512px. writes check.json and
check.csv (per image) to <out>/.

runs in the `sphere` env.

usage:
    python 02_image_restoration/splat/latent_check.py
"""

import argparse
import csv
import glob
import json
import os
import os.path as osp
import sys

import numpy as np
import torch

GROUP = osp.dirname(osp.dirname(osp.abspath(__file__)))  # 02_image_restoration: sphere_ir, baselines, splat
REPO = osp.dirname(GROUP)  # repository root: the shared sphere package and workspace/
sys.path[:0] = [GROUP, REPO]

from sphere_ir.data import load_photo  # noqa: E402
from sphere_ir.degradations import Operator  # noqa: E402
from sphere_ir.latents import angle_deg, consistency_by_group, corrected, unit  # noqa: E402
from sphere_ir.metrics import Metrics, batched_metrics  # noqa: E402
from sphere_ir.model import batched, decode, encode_raw, latent, load_model, null_labels  # noqa: E402

# known damage on the same photos, for scale: (name, task, level, extra noise)
REFERENCES = [("blur 4px", "deblur", 4.0, 0.0), ("blur 8px", "deblur", 8.0, 0.0),
              ("noise 0.2", "denoise", 0.2, 0.0), ("haze 30%", "dehaze", 0.3, 0.02)]


def pair_paths(splat_dir, data_dir, setting):
    """the (render, photo) pairs of one training setting, sorted by render
    path: render paths, the scene and view name of each, and the photo paths"""
    renders = sorted(glob.glob(osp.join(splat_dir, "*", setting, "renders", "*.png")))
    scenes = [q.split(os.sep)[-4] for q in renders]
    names = [osp.splitext(osp.basename(q))[0] for q in renders]
    photos = [glob.glob(osp.join(data_dir, s, "images_4", n + ".*"))[0] for s, n in zip(scenes, names)]
    return renders, scenes, names, photos


def leave_scene_out_fix(dec, z_raw, shift, scenes):
    """the one-step fix (alpha 1) of every render, each scene with the mean
    shift of the other scenes only, so no scene is fixed with its own artifacts"""
    fixed = None
    for g in set(scenes):
        inside = torch.tensor([x == g for x in scenes], device=z_raw.device)
        d = shift[~inside].mean(0, keepdim=True)
        out = batched(dec, corrected(z_raw[inside], d, 1.0))
        if fixed is None:
            fixed = torch.empty((len(z_raw), *out.shape[1:]), dtype=out.dtype, device=out.device)
        fixed[inside] = out
    return fixed


def summarize_setting(scenes, ang, cross, same, scores):
    """one setting's numbers for check.json: median angle, mean consistency
    (overall and per scene), mean psnr and lpips of each image set"""
    return {"n": len(scenes), "scenes": sorted(set(scenes)),
            "angle": float(ang.median()), "cross_scene": float(cross.mean()),
            "same_scene": float(np.nanmean(same.numpy())),
            "cross_scene_by_scene": {g: float(cross[[x == g for x in scenes]].mean())
                                     for g in sorted(set(scenes))},
            **{k: {"psnr": float(v[0].mean()), "lpips": float(v[2].mean())} for k, v in scores.items()}}


def per_image_rows(setting, scenes, names, ang, cross, same, scores):
    """one check.csv row per image: angle, consistency and psnr / lpips of
    each image set"""
    return [dict(setting=setting, scene=scenes[i], image=names[i], angle=round(float(ang[i]), 3),
                 cross_scene=round(float(cross[i]), 4), same_scene=round(float(same[i]), 4),
                 **{f"{k}_{m}": round(float(v[j][i]), 4) for k, v in scores.items()
                    for j, m in [(0, "psnr"), (2, "lpips")]})
            for i in range(len(scenes))]


def median_angle_between_groups(z, groups):
    """median angle in degrees between unit latents [B, ...] of different
    groups (each pair once). uses acos, fine for these large angles"""
    flat = z.flatten(1)
    g = (flat @ flat.T).clamp(-1, 1)
    upper = torch.triu(torch.ones_like(g, dtype=torch.bool), 1)
    diff = torch.tensor([[a != b for b in groups] for a in groups], device=z.device)
    return float(torch.rad2deg(torch.acos(g[upper & diff])).median())


def main():
    """run the check on every training setting, then the references, and save"""
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--splat_dir", default=osp.join(REPO, "workspace/splat"))
    p.add_argument("--data_dir", default=osp.join(REPO, "workspace/datasets/mipnerf360"))
    p.add_argument("--dev_dir", default=osp.join(REPO, "workspace"))
    p.add_argument("--job_dir", default="sphere2-large-imagenet-512px")
    p.add_argument("--settings", nargs="+", default=["6", "12", "all"])
    p.add_argument("--out", default=None, help="default: <splat_dir>/check")
    args = p.parse_args()
    out = args.out or osp.join(args.splat_dir, "check")
    os.makedirs(out, exist_ok=True)

    device = "cuda"
    model, cfg, ptdtype = load_model(args.dev_dir, args.job_dir, device)
    size = cfg.image_size
    metrics = Metrics(device)

    def enc_unit(x):
        """unit-norm latents of a batch"""
        return latent(model, x, ptdtype)

    def enc_raw(x):
        """the encoder's latents of a batch"""
        return encode_raw(model, x, ptdtype)

    def dec(z):
        """decode a batch of latents with no added noise, unconditionally"""
        return decode(model, z, null_labels(model, len(z), device), ptdtype)

    summary, rows, photos = {}, [], {}
    for setting in args.settings:
        renders, scenes, names, photo_paths = pair_paths(args.splat_dir, args.data_dir, setting)
        if not renders:
            print(f"no renders for views={setting}, skipped")
            continue
        gt = torch.stack([load_photo(q, size) for q in photo_paths]).to(device)
        rd = torch.stack([load_photo(q, size) for q in renders]).to(device)

        z_gt = batched(enc_unit, gt)
        z_raw = batched(enc_raw, rd)
        shift = unit(z_raw) - z_gt
        ang = angle_deg(z_gt.flatten(1), unit(z_raw).flatten(1), 1).cpu()
        cross, same = consistency_by_group(shift, scenes)

        fixed = leave_scene_out_fix(dec, z_raw, shift, scenes)
        plain = batched(dec, z_raw)
        # residual fix: keep the render, add only what the subtraction changes,
        # so the model's own reconstruction loss cancels out
        residual = (rd + fixed - plain).clamp(0, 1)
        sc = {k: batched_metrics(metrics, v, gt) for k, v in
              {"render": rd, "encode_decode": plain, "fix": fixed, "residual_fix": residual}.items()}

        res = summarize_setting(scenes, ang, cross, same, sc)
        summary[f"views={setting}"] = res
        rows += per_image_rows(setting, scenes, names, ang, cross, same, sc)
        photos.update({(s, n): (gt[i], z_gt[i]) for i, (s, n) in enumerate(zip(scenes, names))})
        print(f"views={setting}: {len(renders)} pairs | angle {res['angle']:.1f} deg | consistency "
              f"cross-scene {res['cross_scene']:.3f}, same-scene {res['same_scene']:.3f} | render "
              f"{res['render']['psnr']:.2f}/{res['render']['lpips']:.3f} -> fix {res['fix']['psnr']:.2f}/"
              f"{res['fix']['lpips']:.3f} (encode-decode {res['encode_decode']['psnr']:.2f}/"
              f"{res['encode_decode']['lpips']:.3f}) | residual fix {res['residual_fix']['psnr']:.2f}/"
              f"{res['residual_fix']['lpips']:.3f}", flush=True)

    # references: known damage on the same photos (each photo once)
    keys = sorted(photos)
    gt = torch.stack([photos[k][0] for k in keys])
    z_gt = torch.stack([photos[k][1] for k in keys])
    scenes = [k[0] for k in keys]
    ceil = batched_metrics(metrics, batched(dec, batched(enc_raw, gt)), gt)
    refs = {"angle_between_photos_of_different_scenes": median_angle_between_groups(z_gt, scenes),
            "photo_through_model": {"psnr": float(ceil[0].mean()), "lpips": float(ceil[2].mean())}}
    for name, task, level, noise in REFERENCES:
        op = Operator(task, level, size, device, noise, "patchy")
        # batches of 8, the generator of each seeded with its start index
        y = torch.cat([op.degrade(gt[b:b + 8], torch.Generator().manual_seed(b))
                       for b in range(0, len(gt), 8)])
        zy = batched(enc_unit, y)
        cross, same = consistency_by_group(zy - z_gt, scenes)
        refs[name] = {"angle": float(angle_deg(z_gt.flatten(1), zy.flatten(1), 1).median()),
                      "cross_scene": float(cross.mean()), "same_scene": float(np.nanmean(same.numpy()))}
        print(f"reference {name}: angle {refs[name]['angle']:.1f} deg | consistency cross-scene "
              f"{refs[name]['cross_scene']:.3f}, same-scene {refs[name]['same_scene']:.3f}", flush=True)
    summary["references"] = refs
    through = refs["photo_through_model"]
    print(f"photos of different scenes: {refs['angle_between_photos_of_different_scenes']:.1f} deg apart | "
          f"photo through the model {through['psnr']:.2f}/{through['lpips']:.3f}")

    with open(osp.join(out, "check.json"), "w") as f:
        json.dump(summary, f, indent=1)
    with open(osp.join(out, "check.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"saved {out}/check.json and check.csv")


if __name__ == "__main__":
    main()
