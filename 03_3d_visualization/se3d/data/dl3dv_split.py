"""
Train / test split for the 10,000-scene R4 run.
Pool = the first --n scenes of the fixed order (se3d/data/prep_dl3dv.py) that are complete on disk.
Test = --n_test scenes, half indoor and half outdoor, drawn at random (seed 0) only from scenes
after --protect (the first --protect scenes are training scenes of the smaller runs).
Indoor / outdoor = CLIP zero-shot (openai/clip-vit-base-patch32) on each scene's middle frame; only confident
scenes can be test scenes (indoor prob > 0.95 / < 0.3: checked by eye, 0.5 mislabels city and street scenes).

Usage (one GPU, for CLIP):

    python -m se3d.data.dl3dv_split --n 10000 --n_test 250 --protect 1050 [--out <prep>/split10k]

Output: <out>/train.txt (pool order), <out>/test.txt (sorted) and <out>/labels.json
({scene: {"indoor_prob", "label"}} for every candidate scene).
"""
import argparse
import json
import os
import os.path as osp
import random

import torch
from PIL import Image

from se3d.data.prep_dl3dv import OUT

PROMPTS = ["a photo taken indoors, inside a room or building", "a photo taken outdoors, outside under the sky"]
CLIP = "openai/clip-vit-base-patch32"


def indoor_label(q):
    """CLIP indoor probability -> "indoor" (> 0.95), "outdoor" (< 0.3) or "unsure"."""
    return "indoor" if q > 0.95 else "outdoor" if q < 0.3 else "unsure"


def test_candidates(order, pool, protect):
    """Scenes of `pool` whose position in the fixed `order` is at least `protect` (never used by the smaller runs)."""
    return [s for s in pool if order.index(s) >= protect]


def split_scenes(pool, labels, cand, n_test, seed=0):
    """-> (train, test): n_test // 2 indoor and n_test // 2 outdoor test scenes drawn from `cand` (random, `seed`);
    train = the rest of `pool`, in pool order. labels: {scene: {"label": ...}} for every scene of cand."""
    rng = random.Random(seed)
    test = []
    for lab in ("indoor", "outdoor"):
        group = sorted(s for s in cand if labels[s]["label"] == lab)
        test += rng.sample(group, n_test // 2)
    test_set = set(test)
    return [s for s in pool if s not in test_set], test


@torch.no_grad()
def clip_labels(cand, root=OUT, batch=64):
    """CLIP indoor / outdoor label of each scene's middle frame -> {scene: {"indoor_prob", "label"}} (needs a GPU)."""
    from transformers import CLIPModel, CLIPProcessor  # imported here: only this step needs it
    model = CLIPModel.from_pretrained(CLIP).cuda().eval()
    proc = CLIPProcessor.from_pretrained(CLIP)
    labels = {}
    for i in range(0, len(cand), batch):
        ch = cand[i:i + batch]
        ims = []
        for s in ch:
            n = len(json.load(open(osp.join(root, s, "cams.json")))["c2w"])
            ims.append(Image.open(osp.join(root, s, f"{n // 2:05d}.jpg")).convert("RGB"))
        out = model(**proc(text=PROMPTS, images=ims, return_tensors="pt", padding=True).to("cuda"))
        prob = out.logits_per_image.softmax(-1)[:, 0].tolist()  # probability of the indoor prompt
        labels.update({s: {"indoor_prob": q, "label": indoor_label(q)} for s, q in zip(ch, prob)})
    return labels


def build_parser():
    """Command-line options of the split script."""
    p = argparse.ArgumentParser(description="Train / held-out test split of the prepared DL3DV scenes.")
    p.add_argument("--n", type=int, default=10000)
    p.add_argument("--n_test", type=int, default=250)
    p.add_argument("--protect", type=int, default=1050)
    p.add_argument("--out", default=osp.join(OUT, "split10k"))
    return p


def main():
    """Label candidate scenes indoor / outdoor with CLIP and write train.txt, test.txt and labels.json."""
    args = build_parser().parse_args()
    # Pool: the first --n scenes of the fixed order; a scene counts only if its cams.json exists (prep finished)
    order = open(osp.join(OUT, "scenes.txt")).read().split()[:args.n]
    pool = [s for s in order if osp.exists(osp.join(OUT, s, "cams.json"))]
    cand = test_candidates(order, pool, args.protect)
    labels = clip_labels(cand)
    train, test = split_scenes(pool, labels, cand, args.n_test)
    # Save the split and the labels, then print a summary
    os.makedirs(args.out, exist_ok=True)
    open(osp.join(args.out, "train.txt"), "w").write("\n".join(train) + "\n")
    open(osp.join(args.out, "test.txt"), "w").write("\n".join(sorted(test)) + "\n")
    json.dump(labels, open(osp.join(args.out, "labels.json"), "w"), indent=0)
    n_in = sum(v["label"] == "indoor" for v in labels.values())
    n_out = sum(v["label"] == "outdoor" for v in labels.values())
    print(f"pool {len(pool)}, candidates {len(cand)} ({n_in} indoor, {n_out} outdoor, {len(cand) - n_in - n_out} unsure); "
          f"train {len(train)}, test {len(test)} ({args.n_test // 2} indoor + {args.n_test // 2} outdoor)", flush=True)
    print("SPLIT_DONE", flush=True)


if __name__ == "__main__":
    main()
