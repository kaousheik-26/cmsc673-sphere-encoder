"""
Train / test split for the 10,000-scene R4 run.
Pool = the first --n scenes of the fixed order (se3d/data/prep_dl3dv.py) that are complete on disk.
Test = --n_test scenes, half indoor and half outdoor, drawn at random (seed 0) only from scenes
after --protect (the first --protect scenes are training scenes of the smaller runs).
Indoor / outdoor = CLIP zero-shot (openai/clip-vit-base-patch32) on each scene's middle frame; only confident
scenes can be test scenes (indoor prob > 0.95 / < 0.3: checked by eye, 0.5 mislabels city and street scenes).
Writes <out>/{train,test}.txt and <out>/labels.json.
"""
import argparse
import json
import os
import os.path as osp
import random

import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

from se3d.data.prep_dl3dv import OUT

PROMPTS = ["a photo taken indoors, inside a room or building", "a photo taken outdoors, outside under the sky"]


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=10000)
    p.add_argument("--n_test", type=int, default=250)
    p.add_argument("--protect", type=int, default=1050)
    p.add_argument("--out", default=osp.join(OUT, "split10k"))
    args = p.parse_args()
    order = open(osp.join(OUT, "scenes.txt")).read().split()[:args.n]
    pool = [s for s in order if osp.exists(osp.join(OUT, s, "cams.json"))]
    cand = [s for s in pool if order.index(s) >= args.protect]
    model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").cuda().eval()
    proc = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    labels = {}
    for i in range(0, len(cand), 64):
        ch = cand[i:i + 64]
        ims = []
        for s in ch:
            n = len(json.load(open(osp.join(OUT, s, "cams.json")))["c2w"])
            ims.append(Image.open(osp.join(OUT, s, f"{n // 2:05d}.jpg")).convert("RGB"))
        out = model(**proc(text=PROMPTS, images=ims, return_tensors="pt", padding=True).to("cuda"))
        prob = out.logits_per_image.softmax(-1)[:, 0].tolist()
        labels.update({s: {"indoor_prob": q, "label": "indoor" if q > 0.95 else "outdoor" if q < 0.3 else "unsure"}
                       for s, q in zip(ch, prob)})
    rng = random.Random(0)
    test = []
    for lab in ("indoor", "outdoor"):
        group = sorted(s for s in cand if labels[s]["label"] == lab)
        test += rng.sample(group, args.n_test // 2)
    test_set = set(test)
    train = [s for s in pool if s not in test_set]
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
