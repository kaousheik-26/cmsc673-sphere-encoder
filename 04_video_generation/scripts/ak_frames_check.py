"""Alignment check: re-encode frames with the frozen SE2 encoder and measure the angle to the stored AK latents.

For --n_videos random videos x --n_frames random frames each, encodes (fp32, as scripts/ak_encode.py):
  raw   : read_clip(video, 8 fps, 256, max_frames=n_frames) uint8 frames (the exact encoder input, fp16-storage floor)
  disk  : the cached JPEGs via scripts/ak_frames.load_window (skipped with --no_disk)
  q<Q>_<444|420>   : the raw frames JPEG'd in memory with PIL (--variants, e.g. 95:0,95:2) -- for choosing the format
and reports geo angle (deg) to the stored latent row start+j, plus the angle to the neighbouring rows j-1/j+1 as an
off-by-one control, PSNR vs raw and JPEG bytes/frame.

  CUDA_VISIBLE_DEVICES=0 python 04_video_generation/scripts/ak_frames_check.py --n_videos 10 --n_frames 3
"""
import argparse
import glob
import io
import json
import os.path as osp
import random
import sys

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, osp.dirname(osp.dirname(osp.abspath(__file__))))
sys.path.insert(0, osp.dirname(osp.abspath(__file__)))
from ak_frames import FRAMES, load_window  # noqa: E402
from halfsphere.backbone import SE2Backbone  # noqa: E402
from spherevideo.baselines import geo_deg  # noqa: E402
from spherevideo.ucf101 import read_clip, to_unit  # noqa: E402

AK = "/fs/gamma-projects/audio/aryanvib/datasets/animal_kingdom"
p = argparse.ArgumentParser()
p.add_argument("--latents", default=f"{AK}/se2_base256_fps8")
p.add_argument("--root", default=f"{AK}/dataset")
p.add_argument("--frames", default=FRAMES)
p.add_argument("--n_videos", type=int, default=10)
p.add_argument("--n_frames", type=int, default=3)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--no_disk", action="store_true")
p.add_argument("--variants", default="95:0,95:2", help="in-memory JPEG variants quality:subsampling (0=4:4:4, 2=4:2:0)")
p.add_argument("--lsb_noise", action="store_true", help="also encode raw + uniform +-1 LSB noise (sensitivity control)")
p.add_argument("--out", default="")
args = p.parse_args()


def jpeg_roundtrip(a, sub, q=95):
    """a uint8 [K,3,H,W] -> (roundtripped uint8 [K,3,H,W], mean bytes)."""
    out, nb = [], 0
    for im in a.permute(0, 2, 3, 1).numpy():
        b = io.BytesIO()
        Image.fromarray(np.ascontiguousarray(im)).save(b, format="JPEG", quality=q, subsampling=sub)
        nb += b.tell()
        b.seek(0)
        out.append(np.asarray(Image.open(b).convert("RGB")))
    return torch.from_numpy(np.stack(out)).permute(0, 3, 1, 2), nb / len(out)


def psnr(a, b):
    mse = ((a.float() - b.float()) ** 2).flatten(1).mean(1)
    return (10 * torch.log10(255.0 ** 2 / mse.clamp(min=1e-10))).tolist()


@torch.no_grad()
def main():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dev = torch.device("cuda")
    bb = SE2Backbone.from_checkpoint("sphere2-base-imagenet-256px", dev_dir="workspace", device=dev,
                                     compute_dtype=torch.float32)
    row_shape = tuple(bb.latent_shape)
    vids = []
    for f in sorted(glob.glob(osp.join(args.latents, "rank*", "index.json"))):
        for v in json.load(open(f))["videos"]:
            vids.append((v["video_id"], int(v["start"]), int(v["n_frames"]), osp.dirname(f)))
    vids.sort()
    rng = random.Random(args.seed)
    pick = rng.sample(vids, args.n_videos)
    mms = {}
    VAR = [(f"q{q}_{'444' if int(s) == 0 else '420'}", int(q), int(s)) for q, s in (v.split(":") for v in args.variants.split(",") if v)]
    res = {k: [] for k in ["raw", "disk"] + [v[0] for v in VAR]}
    ctrl, ps, sizes, rows = [], {k: [] for k in ["disk"] + [v[0] for v in VAR]}, {v[0]: [] for v in VAR}, []
    for vid, start, n, shard in pick:
        if shard not in mms:
            nrow = osp.getsize(osp.join(shard, "latents.f16")) // (2 * int(np.prod(row_shape)))
            mms[shard] = np.memmap(osp.join(shard, "latents.f16"), dtype=np.float16, mode="r", shape=(nrow, *row_shape))
        js = sorted(rng.sample(range(1, n - 1), args.n_frames))
        raw = read_clip(osp.join(args.root, f"{vid}.mp4"), 8.0, 256, max_frames=n)
        assert raw.shape[0] == n, (vid, raw.shape, n)
        raw = raw[js]
        imgs = {"raw": raw}
        for name, q, s in VAR:
            imgs[name], nb = jpeg_roundtrip(raw, s, q)
            sizes[name].append(nb)
        if args.lsb_noise:  # encoder-sensitivity control: raw + uniform {-1, 0, +1} per channel value
            g = torch.Generator().manual_seed(rng.randrange(1 << 30))
            imgs["raw_pm1lsb"] = (raw.short() + torch.randint(-1, 2, raw.shape, generator=g)).clamp(0, 255).to(torch.uint8)
            ps.setdefault("raw_pm1lsb", [])
            res.setdefault("raw_pm1lsb", [])
        if not args.no_disk:
            imgs["disk"] = load_window(vid, 0, js, args.frames)
        zs = torch.from_numpy(np.stack([mms[shard][start + j] for j in js])).float().to(dev)
        zn = torch.from_numpy(np.stack([mms[shard][start + j + d] for j in js for d in (-1, 1)])).float().to(dev)
        for k, x in imgs.items():
            z = bb.encode(to_unit(x).to(dev))
            res[k] += geo_deg(z, zs).tolist()
            if k in ps:
                ps[k] += psnr(x, raw)
            if k == ("raw" if args.no_disk else "disk"):
                ctrl += geo_deg(z.repeat_interleave(2, 0), zn).tolist()
        rows.append({"video_id": vid, "frames": js,
                     **{k: [round(a, 3) for a in res[k][-len(js):]] for k in imgs}})
        print(json.dumps(rows[-1]), flush=True)

    def st(v):
        v = np.array(v)
        return {"mean": round(float(v.mean()), 3), "median": round(float(np.median(v)), 3),
                "max": round(float(v.max()), 3), "n": int(v.size)} if v.size else None

    summ = {"angle_deg_to_stored_latent": {k: st(v) for k, v in res.items() if v},
            "angle_deg_to_neighbour_rows_(off_by_one_control)": st(ctrl),
            "psnr_vs_raw_db": {k: st(v) for k, v in ps.items() if v},
            "jpeg_bytes_per_frame": {k: round(float(np.mean(v))) for k, v in sizes.items()},
            "videos": rows}
    print(json.dumps({k: v for k, v in summ.items() if k != "videos"}, indent=1))
    if args.out:
        json.dump(summ, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
