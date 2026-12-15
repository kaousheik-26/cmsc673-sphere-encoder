"""SE2 reconstruction quality on UCF-101 frames: encode -> decode(angle 0, null class) -> PSNR / LPIPS (vgg).

Sets:
  hr_test_vid  HorseRiding test clips (groups 01-07) read with the video pipeline (ffmpeg, 8 fps), 1 frame per second
  hr_test      HorseRiding frames in ucf101_frames/test.json (1 per clip)
  hr_val       HorseRiding frames in ucf101_frames/val.json  (selection set)
  val1k        fixed 1000-frame subset of ucf101_frames/val.json, all classes (selection set)

  python 04_video_generation/scripts/eval_recon.py --tag base
  python 04_video_generation/scripts/eval_recon.py --tag ft --dev_dir workspace/decft --job_dir <ft job> --ckpt ep0009.pth --key ema_model
"""
import argparse
import json
import os
import os.path as osp
import random

import numpy as np
import torch
from PIL import Image

from halfsphere.backbone import SE2Backbone
from halfsphere.metrics import HalfLPIPS
from spherevideo.ucf101 import assign_split, list_clips, read_clip, to_unit

p = argparse.ArgumentParser()
p.add_argument("--dev_dir", default="workspace")
p.add_argument("--job_dir", default="sphere2-base-imagenet-256px")
p.add_argument("--ckpt", default=None, help="ckpt file name inside <dev_dir>/experiments/<job_dir>/ckpt")
p.add_argument("--key", default="ema_model", help="state-dict key in the checkpoint (ema_model | model)")
p.add_argument("--frames", default="workspace/datasets/ucf101_frames")
p.add_argument("--root", default="workspace/datasets/ucf101")
p.add_argument("--sets", nargs="+", default=["hr_test_vid", "hr_test", "hr_val", "val1k"])
p.add_argument("--out", default="workspace/runs/decoder_ft/recon")
p.add_argument("--tag", required=True)
p.add_argument("--bs", type=int, default=32)
p.add_argument("--save_examples", type=int, default=6, help="save first N hr_test_vid recons (uint8 npz) for contact sheets")
args = p.parse_args()


def load_frame(path, S):
    """Resize short side to S (bicubic) + center crop, same geometry as the ffmpeg video reader."""
    im = Image.open(path).convert("RGB")
    w, h = im.size
    r = S / min(w, h)
    nw, nh = max(S, round(w * r)), max(S, round(h * r))
    im = im.resize((nw, nh), Image.BICUBIC)
    l, t = (nw - S) // 2, (nh - S) // 2
    im = im.crop((l, t, l + S, t + S))
    return torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1)


def frames_set(name, S):
    if name == "hr_test_vid":
        clips = list_clips(args.root, ["HorseRiding"])
        sp = assign_split(clips, args.root)
        out = []
        for c, s in zip(clips, sp):
            if s != "test":
                continue
            x = read_clip(osp.join(args.root, "UCF-101", c["rel"]), 8, S, None)
            out.append(x[::8])
        return torch.cat(out)
    js, cls, n = {"hr_test": ("test.json", "HorseRiding", None), "hr_val": ("val.json", "HorseRiding", None),
                  "val1k": ("val.json", None, 1000)}[name]
    rows = [json.loads(l) for l in open(osp.join(args.frames, js))]
    if cls:
        rows = [r for r in rows if r["class_name"] == cls]
    if n:
        rows = random.Random(0).sample(rows, n)
    return torch.stack([load_frame(osp.join(args.frames, r["image_path"]), S) for r in rows])


def load_backbone(dev):
    if args.ckpt is None or args.key == "ema_model":
        return SE2Backbone.from_checkpoint(args.job_dir, ckpt_fname=args.ckpt, dev_dir=args.dev_dir, device=dev)
    bb = SE2Backbone.from_checkpoint(args.job_dir, ckpt_fname=args.ckpt, dev_dir=args.dev_dir, device=dev)
    sd = torch.load(bb.ckpt_path, map_location="cpu", weights_only=True)[args.key]
    sd = {k.removeprefix("module.").removeprefix("_orig_mod."): v for k, v in sd.items()}
    bb.g.load_state_dict(sd, strict=True)
    return bb


@torch.no_grad()
def main():
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    bb = load_backbone(dev)
    lp = HalfLPIPS(dev, ckpt_dir="workspace/pretrained/lpips")
    S = bb.image_size
    os.makedirs(args.out, exist_ok=True)
    res = {"tag": args.tag, "dev_dir": args.dev_dir, "job_dir": args.job_dir, "ckpt": bb.ckpt_path, "key": args.key}
    for name in args.sets:
        X = frames_set(name, S)
        psnr, lpv, recs = [], [], []
        for i in range(0, X.shape[0], args.bs):
            x = to_unit(X[i:i + args.bs]).to(dev)
            y = bb.decode(bb.encode(x), 0.0).clamp(-1, 1)
            mse = ((x - y) / 2).square().mean((1, 2, 3))
            psnr.append(10 * torch.log10(1 / mse.clamp_min(1e-10)))
            lpv.append(lp.full(x, y))
            if name == "hr_test_vid" and args.save_examples:
                recs.append(((y + 1) * 127.5).round().clamp(0, 255).byte().cpu())
        psnr, lpv = torch.cat(psnr), torch.cat(lpv)
        res[name] = {"n": int(X.shape[0]), "psnr": float(psnr.mean()), "lpips": float(lpv.mean()),
                     "psnr_se": float(psnr.std() / psnr.numel() ** 0.5), "lpips_se": float(lpv.std() / lpv.numel() ** 0.5),
                     "psnr_all": [round(v, 4) for v in psnr.tolist()], "lpips_all": [round(v, 5) for v in lpv.tolist()]}
        print(name, {k: v for k, v in res[name].items() if not k.endswith("_all")}, flush=True)
        if name == "hr_test_vid" and args.save_examples:
            idx = torch.linspace(0, X.shape[0] - 1, args.save_examples).round().long()  # spread over test clips
            np.savez_compressed(osp.join(args.out, f"examples_{args.tag}.npz"), orig=X[idx].numpy(),
                                rec=torch.cat(recs)[idx].numpy(), idx=idx.numpy())
    with open(osp.join(args.out, f"{args.tag}.json"), "w") as fh:
        json.dump(res, fh, indent=2)


if __name__ == "__main__":
    main()
