"""Check that a decoder fine-tune left SE2's encoder untouched: every encoder.* tensor (raw model and EMA) equals the
base EMA weights, and latents of real frames are identical.

  python 04_video_generation/scripts/verify_encoder_frozen.py --ft workspace/decft/experiments/<job>/ckpt/ep0000.pth
"""
import argparse
import json
import os.path as osp
import random

import torch

from halfsphere.backbone import SE2Backbone

p = argparse.ArgumentParser()
p.add_argument("--base", default="workspace/experiments/sphere2-base-imagenet-256px/ckpt/ep0299.pth")
p.add_argument("--ft", required=True)
p.add_argument("--frames", default="workspace/datasets/ucf101_frames")
args = p.parse_args()

base = torch.load(args.base, map_location="cpu", weights_only=True)["ema_model"]
ft = torch.load(args.ft, map_location="cpu", weights_only=True)
enc_keys = [k for k in base if k.startswith("encoder.")]
print(f"{len(enc_keys)} encoder tensors, {sum(base[k].numel() for k in enc_keys) / 1e6:.1f}M values")
for key in ["model", "ema_model"]:
    sd = {k.removeprefix("module."): v for k, v in ft[key].items()}
    diff = [k for k in enc_keys if not torch.equal(sd[k], base[k])]
    dec = [k for k in base if k.startswith("decoder.") and not torch.equal(sd[k], base[k])]
    extra = [k for k in sd if k.startswith("encoder.") and k not in base]
    print(f"{key}: encoder tensors changed = {len(diff)} {diff[:5]}, extra encoder keys = {extra[:5]}, "
          f"decoder tensors changed = {len(dec)}")

# latent equality on real frames: base backbone vs the same backbone with the FT EMA weights loaded
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

dev = torch.device("cuda")
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
bb = SE2Backbone.from_checkpoint("sphere2-base-imagenet-256px", ckpt_fname="ep0299.pth", device=dev)
rows = [json.loads(l) for l in open(osp.join(args.frames, "val.json"))]
rows = random.Random(1).sample(rows, 16)
ims = []
for r in rows:
    im = Image.open(osp.join(args.frames, r["image_path"])).convert("RGB").resize((341, 256), Image.BICUBIC)
    ims.append(torch.from_numpy(np.asarray(im)[:, 42:298].copy()).permute(2, 0, 1))
x = torch.stack(ims).float().div(127.5).sub(1).to(dev)
with torch.no_grad():
    z0 = bb.encode(x)
    sd = {k.removeprefix("module."): v for k, v in ft["ema_model"].items()}
    bb.g.load_state_dict(sd, strict=True)
    z1 = bb.encode(x)
print(f"latents: max |dz| = {(z0 - z1).abs().max().item():.3e}, identical = {torch.equal(z0, z1)}")
