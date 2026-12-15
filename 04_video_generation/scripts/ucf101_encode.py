"""Encode UCF-101 clips into the frozen SE2 latent space, one ragged fp16 cache per class.

Layout: <out>/<Class>/latents.f16 (raw fp16 [F, 256, 384]) + index.json (per clip: rel, length, starts[view]).
View 0 is the clip, view 1 (with --flip 1) its horizontal mirror. Whole clips are stored (no window cut, no
drops), so the trainer can sample any start. Classes already finished (index.json present) are skipped.

  python 04_video_generation/scripts/ucf101_encode.py --classes HorseRiding Biking --fps 8 --flip 1
  python 04_video_generation/scripts/ucf101_encode.py --classes all --rank 0 --world 4     # shard classes over 4 GPUs
"""
import argparse
import json
import logging
import os
import os.path as osp
import time

import torch

from halfsphere.backbone import SE2Backbone
from halfsphere.geometry import angle_deg
from spherevideo.ucf101 import ClipDataset, list_clips, to_unit

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger(__name__)

p = argparse.ArgumentParser()
p.add_argument("--root", default="workspace/datasets/ucf101")
p.add_argument("--out", default="workspace/ucf101_cache/fps8_imagenet256")
p.add_argument("--dev_dir", default="workspace")
p.add_argument("--job_dir", default="sphere2-base-imagenet-256px")
p.add_argument("--classes", nargs="+", required=True)
p.add_argument("--fps", type=float, default=8.0)
p.add_argument("--flip", type=int, default=1)
p.add_argument("--max_frames", type=int, default=0, help="0 = whole clip")
p.add_argument("--bs", type=int, default=128)
p.add_argument("--workers", type=int, default=6)
p.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"], help="encoder compute dtype")
p.add_argument("--groups", type=int, nargs="+", default=[], help="only these groups (default all)")
p.add_argument("--clips_per_group", type=int, default=0, help="keep the first N clips of each group (0 = all)")
p.add_argument("--exclude", nargs="+", default=[], help="classes to skip")
p.add_argument("--rank", type=int, default=0)
p.add_argument("--world", type=int, default=1)
args = p.parse_args()


@torch.no_grad()
def encode(bb, x_u8, dev):
    x = to_unit(x_u8)
    return torch.cat([bb.encode(x[i:i + args.bs].to(dev, non_blocking=True)) for i in range(0, x.shape[0], args.bs)])


def main():
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    classes = sorted(os.listdir(osp.join(args.root, "UCF-101"))) if args.classes == ["all"] else args.classes
    classes = [c for c in classes if c not in args.exclude][args.rank::args.world]
    bb = SE2Backbone.from_checkpoint(args.job_dir, dev_dir=args.dev_dir, device=dev,
                                     compute_dtype=torch.bfloat16 if args.dtype == "bfloat16" else torch.float32)
    size = bb.image_size
    for cls in classes:
        d = osp.join(args.out, cls)
        if osp.exists(osp.join(d, "index.json")):
            logger.info(f"{cls}: cached, skip")
            continue
        os.makedirs(d, exist_ok=True)
        clips = list_clips(args.root, [cls])
        if args.groups:
            clips = [c for c in clips if c["group"] in args.groups]
        if args.clips_per_group:
            clips = [c for c in clips if c["clip"] <= args.clips_per_group]
        dl = torch.utils.data.DataLoader(ClipDataset(args.root, clips, args.fps, size, args.max_frames), batch_size=None,
                                         num_workers=args.workers, prefetch_factor=4, pin_memory=True)
        rows, off, t0, step1 = [], 0, time.time(), []
        with open(osp.join(d, "latents.f16.tmp"), "wb") as fh:
            for x, c in dl:
                starts = []
                for v in range(1 + bool(args.flip)):
                    z = encode(bb, x.flip(-1) if v else x, dev)
                    if v == 0 and z.shape[0] > 1:
                        step1.append(float(angle_deg(z[:-1], z[1:]).mean()))
                    fh.write(z.half().cpu().numpy().tobytes())
                    starts.append(off)
                    off += z.shape[0]
                rows.append({"rel": c["rel"], "length": int(x.shape[0]), "starts": starts})
        os.replace(osp.join(d, "latents.f16.tmp"), osp.join(d, "latents.f16"))
        idx = {"cls": cls, "fps": args.fps, "image_size": size, "job_dir": args.job_dir, "ckpt_path": bb.ckpt_path,
               "encoder_dtype": args.dtype, "flip": bool(args.flip), "latent_shape": list(bb.latent_shape),
               "n_frames": off, "clips": rows}
        with open(osp.join(d, "index.json"), "w") as fh:
            json.dump(idx, fh)
        L = [r["length"] for r in rows]
        logger.info(f"{cls}: {len(rows)} clips, {off} latents ({off * 2 * torch.Size(bb.latent_shape).numel() / 2**30:.2f} GiB), "
                    f"len {min(L)}-{max(L)} (mean {sum(L) / len(L):.1f}) frames, mean 1-step {sum(step1) / max(len(step1), 1):.2f} deg, "
                    f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
