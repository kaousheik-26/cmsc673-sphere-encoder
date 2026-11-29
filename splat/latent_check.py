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
    python splat/latent_check.py
"""

import argparse
import csv
import glob
import json
import os
import os.path as osp
import sys
from collections import defaultdict

import numpy as np
import torch
from PIL import Image

REPO = osp.dirname(osp.dirname(osp.abspath(__file__)))
sys.path.insert(0, osp.join(REPO, "inverse"))
import run_inverse as ri  # noqa: E402
from latent_analysis import angle_deg, latent  # noqa: E402
from latent_shift import corrected, encode_raw, unit  # noqa: E402
from shift_direct import decode  # noqa: E402
from sphere.loader import center_crop_arr  # noqa: E402

# known damage on the same photos, for scale: (name, task, level, extra noise)
REFERENCES = [("blur 4px", "deblur", 4.0, 0.0), ("blur 8px", "deblur", 8.0, 0.0),
              ("noise 0.2", "denoise", 0.2, 0.0), ("haze 30%", "dehaze", 0.3, 0.02)]


def load(path, size):
    img = center_crop_arr(Image.open(path).convert("RGB"), size)
    return torch.from_numpy(np.asarray(img, dtype=np.float32) / 255).permute(2, 0, 1)


def batched(fn, x, bs=8):
    return torch.cat([fn(x[b:b + bs]) for b in range(0, len(x), bs)])


def batched_metrics(metrics, x, ref, bs=16):
    """per-image psnr, ssim, lpips, a batch at a time to bound memory"""
    parts = [metrics(x[b:b + bs], ref[b:b + bs]) for b in range(0, len(x), bs)]
    return tuple(torch.cat([p[k] for p in parts]) for k in range(3))


def consistency(shift, groups):
    """per image: cosine with the mean shift of other scenes, and of the other
    views of its own scene"""
    flat = shift.flatten(1)
    cross, same = torch.zeros(len(flat)), torch.full((len(flat),), float("nan"))
    for g in set(groups):
        inside = torch.tensor([x == g for x in groups])
        mask = inside.to(flat.device)
        others = flat[~mask].mean(0, keepdim=True)
        cross[inside] = torch.nn.functional.cosine_similarity(flat[mask], others).cpu()
        if inside.sum() > 1:
            loo = (flat[mask].sum(0, keepdim=True) - flat[mask]) / (inside.sum().item() - 1)
            same[inside] = torch.nn.functional.cosine_similarity(flat[mask], loo).cpu()
    return cross, same


def main():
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
    model, cfg, ptdtype = ri.load_model(args.dev_dir, args.job_dir, device)
    size = cfg.image_size
    metrics = ri.Metrics(device)
    nulls = lambda n: torch.full((n,), model.num_classes, device=device)  # noqa: E731
    enc_unit = lambda x: latent(model, x, ptdtype)  # noqa: E731
    enc_raw = lambda x: encode_raw(model, x, ptdtype)  # noqa: E731
    dec = lambda z: decode(model, z, nulls(len(z)), ptdtype)  # noqa: E731

    summary, rows, photos = {}, [], {}
    for setting in args.settings:
        pairs = sorted(glob.glob(osp.join(args.splat_dir, "*", setting, "renders", "*.png")))
        if not pairs:
            print(f"no renders for views={setting}, skipped")
            continue
        scenes = [p.split(os.sep)[-4] for p in pairs]
        names = [osp.splitext(osp.basename(p))[0] for p in pairs]
        gt_paths = [glob.glob(osp.join(args.data_dir, s, "images_4", n + ".*"))[0] for s, n in zip(scenes, names)]
        gt = torch.stack([load(q, size) for q in gt_paths]).to(device)
        rd = torch.stack([load(q, size) for q in pairs]).to(device)

        z_gt = batched(enc_unit, gt)
        z_raw = batched(enc_raw, rd)
        shift = unit(z_raw) - z_gt
        ang = angle_deg(z_gt.flatten(1), unit(z_raw).flatten(1), 1).cpu()
        cross, same = consistency(shift, scenes)

        # fix preview: direction from the other scenes only
        fixed = torch.empty_like(rd)
        for g in set(scenes):
            inside = torch.tensor([x == g for x in scenes], device=device)
            d = shift[~inside].mean(0, keepdim=True)
            fixed[inside] = batched(dec, corrected(z_raw[inside], d, 1.0))
        plain = batched(dec, z_raw)
        # residual fix: keep the render, add only what the subtraction changes,
        # so the model's own reconstruction loss cancels out
        residual = (rd + fixed - plain).clamp(0, 1)
        sc = {k: batched_metrics(metrics, v, gt) for k, v in
              {"render": rd, "encode_decode": plain, "fix": fixed, "residual_fix": residual}.items()}

        res = {"n": len(pairs), "scenes": sorted(set(scenes)),
               "angle": float(ang.median()), "cross_scene": float(cross.mean()),
               "same_scene": float(np.nanmean(same.numpy())),
               "cross_scene_by_scene": {g: float(cross[[x == g for x in scenes]].mean()) for g in sorted(set(scenes))},
               **{k: {"psnr": float(v[0].mean()), "lpips": float(v[2].mean())} for k, v in sc.items()}}
        summary[f"views={setting}"] = res
        for i in range(len(pairs)):
            rows.append(dict(setting=setting, scene=scenes[i], image=names[i], angle=round(float(ang[i]), 3),
                             cross_scene=round(float(cross[i]), 4), same_scene=round(float(same[i]), 4),
                             **{f"{k}_{m}": round(float(v[j][i]), 4) for k, v in sc.items()
                                for j, m in [(0, "psnr"), (2, "lpips")]}))
        photos.update({(s, n): (gt[i], z_gt[i]) for i, (s, n) in enumerate(zip(scenes, names))})
        print(f"views={setting}: {len(pairs)} pairs | angle {res['angle']:.1f} deg | consistency cross-scene "
              f"{res['cross_scene']:.3f}, same-scene {res['same_scene']:.3f} | render "
              f"{res['render']['psnr']:.2f}/{res['render']['lpips']:.3f} -> fix {res['fix']['psnr']:.2f}/"
              f"{res['fix']['lpips']:.3f} (encode-decode {res['encode_decode']['psnr']:.2f}/"
              f"{res['encode_decode']['lpips']:.3f}) | residual fix {res['residual_fix']['psnr']:.2f}/"
              f"{res['residual_fix']['lpips']:.3f}", flush=True)

    # references on the same photos
    keys = sorted(photos)
    gt = torch.stack([photos[k][0] for k in keys])
    z_gt = torch.stack([photos[k][1] for k in keys])
    scenes = [k[0] for k in keys]
    flat = z_gt.flatten(1)
    g = (flat @ flat.T).clamp(-1, 1)
    upper = torch.triu(torch.ones_like(g, dtype=torch.bool), 1)
    diff_scene = torch.tensor([[a != b for b in scenes] for a in scenes], device=device)
    ceil = batched_metrics(metrics, batched(dec, batched(enc_raw, gt)), gt)
    refs = {"angle_between_photos_of_different_scenes": float(torch.rad2deg(torch.acos(g[upper & diff_scene])).median()),
            "photo_through_model": {"psnr": float(ceil[0].mean()), "lpips": float(ceil[2].mean())}}
    for name, task, level, noise in REFERENCES:
        y = torch.cat([ri.Operator(task, level, size, device, noise, "patchy").degrade(
            gt[b:b + 8], torch.Generator().manual_seed(b)) for b in range(0, len(gt), 8)])
        zy = batched(enc_unit, y)
        cross, same = consistency(zy - z_gt, scenes)
        refs[name] = {"angle": float(angle_deg(flat, zy.flatten(1), 1).median()),
                      "cross_scene": float(cross.mean()), "same_scene": float(np.nanmean(same.numpy()))}
        print(f"reference {name}: angle {refs[name]['angle']:.1f} deg | consistency cross-scene "
              f"{refs[name]['cross_scene']:.3f}, same-scene {refs[name]['same_scene']:.3f}", flush=True)
    summary["references"] = refs
    print(f"photos of different scenes: {refs['angle_between_photos_of_different_scenes']:.1f} deg apart | "
          f"photo through the model {refs['photo_through_model']['psnr']:.2f}/{refs['photo_through_model']['lpips']:.3f}")

    with open(osp.join(out, "check.json"), "w") as f:
        json.dump(summary, f, indent=1)
    with open(osp.join(out, "check.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"saved {out}/check.json and check.csv")


if __name__ == "__main__":
    main()
