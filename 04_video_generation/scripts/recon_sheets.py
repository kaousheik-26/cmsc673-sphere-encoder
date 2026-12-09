"""Contact sheets original | baseline recon | fine-tuned recon from eval_recon.py example dumps.

  python 04_video_generation/scripts/recon_sheets.py --base workspace/runs/decoder_ft/recon/examples_base.npz \
      --ft workspace/runs/decoder_ft/recon/examples_ft.npz --out _setup/ucf/page/decoder --n 4
"""
import argparse
import os
import os.path as osp

import numpy as np
from PIL import Image, ImageDraw

p = argparse.ArgumentParser()
p.add_argument("--base", required=True)
p.add_argument("--ft", required=True)
p.add_argument("--out", required=True)
p.add_argument("--n", type=int, default=4)
p.add_argument("--labels", nargs=3, default=["original", "SE2 decoder", "fine-tuned decoder"])
args = p.parse_args()

b, f = np.load(args.base), np.load(args.ft)
assert np.array_equal(b["orig"], f["orig"]), "example frames differ between runs"
os.makedirs(args.out, exist_ok=True)
for i in range(min(args.n, b["orig"].shape[0])):
    tiles = [b["orig"][i], b["rec"][i], f["rec"][i]]
    row = np.concatenate([t.transpose(1, 2, 0) for t in tiles], axis=1)
    im = Image.fromarray(row)
    d = ImageDraw.Draw(im)
    for j, lab in enumerate(args.labels):
        d.rectangle([j * 256 + 4, 4, j * 256 + 8 + 7 * len(lab), 18], fill=(0, 0, 0))
        d.text((j * 256 + 6, 5), lab, fill=(255, 255, 255))
    im.save(osp.join(args.out, f"recon_{i}.jpg"), quality=85)
print("saved", min(args.n, b["orig"].shape[0]), "sheets to", args.out)
