"""Encode Animal Kingdom (video grounding) videos into the frozen SE2 latent space: 8 fps frames, one contiguous
block per video, keeping only the frames of complete back-to-back --window (33) frame windows (trailing remainder
dropped; videos with < 33 frames listed under "skipped"). Sample windows are defined by scripts/ak_manifest.py.

Frames come from spherevideo.ucf101.read_clip (8 fps, short side -> 256 bicubic, centre crop 256). No flips.
Encoder compute in float32 (as the UCF caches), latents stored as fp16 (like UCF: raw fp16 [N, 256, 384]).

Shard per rank: <out>/rank{r}/latents.f16 + index.json; index "videos": [{video_id, start (row offset), n_frames,
duration_s (ffprobe, from probe.json)}]. Videos are sharded by sorted index (names[rank::world]). Resumable:
progress.jsonl is appended (and fsynced) after each video's latents; on restart latents.f16 is truncated to what
the log covers and finished videos are skipped. Undecodable videos are recorded under "failed".

  python 04_video_generation/scripts/ak_encode.py --rank 0 --world 4
"""
import argparse
import json
import logging
import os
import os.path as osp
import time

import torch

from halfsphere.backbone import SE2Backbone
from spherevideo.ucf101 import read_clip, to_unit

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger(__name__)

AK = "/fs/gamma-projects/audio/aryanvib/datasets/animal_kingdom"
p = argparse.ArgumentParser()
p.add_argument("--root", default=f"{AK}/dataset")
p.add_argument("--out", default=f"{AK}/se2_base256_fps8")
p.add_argument("--probe", default="", help="probe.json from ak_probe.py (default <out>/probe.json)")
p.add_argument("--dev_dir", default="workspace")
p.add_argument("--job_dir", default="sphere2-base-imagenet-256px")
p.add_argument("--fps", type=float, default=8.0)
p.add_argument("--window", type=int, default=33, help="store only frames in complete back-to-back windows of N frames (0 = all)")
p.add_argument("--max_frames", type=int, default=0, help="decode at most the first N frames per video (0 = all)")
p.add_argument("--limit", type=int, default=0, help="only the first N videos of this rank (smoke test)")
p.add_argument("--bs", type=int, default=120)
p.add_argument("--workers", type=int, default=2)
p.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"], help="encoder compute dtype")
p.add_argument("--rank", type=int, default=0)
p.add_argument("--world", type=int, default=1)
args = p.parse_args()


class VideoDataset(torch.utils.data.Dataset):
    def __init__(self, names):
        self.names = names

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        n = self.names[i]
        try:
            return n, read_clip(osp.join(args.root, n), args.fps, 256, args.max_frames), None
        except Exception as e:  # noqa: BLE001  (corrupt / undecodable video: record, don't crash the rank)
            return n, None, repr(e)[:500]


@torch.no_grad()
def encode(bb, x_u8, dev):
    x = to_unit(x_u8)
    return torch.cat([bb.encode(x[i:i + args.bs].to(dev, non_blocking=True)) for i in range(0, x.shape[0], args.bs)])


def load_progress(log):
    recs = []
    if osp.exists(log):
        for line in open(log):
            try:
                recs.append(json.loads(line))
            except json.JSONDecodeError:  # torn last line from an interrupted step
                break
    return recs


def main():
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    d = osp.join(args.out, f"rank{args.rank}")
    os.makedirs(d, exist_ok=True)
    probe = {v["video_id"]: v for v in json.load(open(args.probe or osp.join(args.out, "probe.json")))["videos"]}
    names = sorted(f for f in os.listdir(args.root) if f.endswith(".mp4"))[args.rank::args.world]
    if args.limit:
        names = names[: args.limit]
    log, lat = osp.join(d, "progress.jsonl"), osp.join(d, "latents.f16")
    recs = load_progress(log)
    with open(log, "w") as fh:  # rewrite without a possibly torn tail
        for r in recs:
            fh.write(json.dumps(r) + "\n")
    done = {r["video_id"] for r in recs}
    rows = sum(r.get("n_frames", 0) for r in recs)
    bb = SE2Backbone.from_checkpoint(args.job_dir, dev_dir=args.dev_dir, device=dev,
                                     compute_dtype=torch.bfloat16 if args.dtype == "bfloat16" else torch.float32)
    assert bb.image_size == 256, bb.image_size
    row_bytes = 2 * torch.Size(bb.latent_shape).numel()
    if osp.exists(lat):
        sz = osp.getsize(lat)
        assert sz >= rows * row_bytes, f"{lat}: {sz} bytes < {rows} logged rows"
        if sz > rows * row_bytes:
            logger.info(f"truncating {lat} from {sz} to {rows * row_bytes} bytes (unlogged tail)")
            os.truncate(lat, rows * row_bytes)
    todo = [n for n in names if osp.splitext(n)[0] not in done]
    logger.info(f"rank {args.rank}/{args.world}: {len(names)} videos, {len(done)} done ({rows} rows), {len(todo)} to go")
    dl = torch.utils.data.DataLoader(VideoDataset(todo), batch_size=None, num_workers=args.workers,
                                     prefetch_factor=2 if args.workers else None, pin_memory=True)
    t0, nf, nv = time.time(), 0, 0
    with open(lat, "ab") as fl, open(log, "a") as fh:
        for n, x, err in dl:
            vid = osp.splitext(n)[0]
            if err is not None:
                rec = {"video_id": vid, "failed": err}
                logger.warning(f"{vid}: FAILED {err}")
            else:
                D = int(x.shape[0])
                T = D // args.window * args.window if args.window else D  # drop the trailing partial window
                pv = probe.get(vid, {})
                dur = pv.get("stream_duration") or pv.get("format_duration")
                if T == 0:
                    rec = {"video_id": vid, "decoded_frames": D, "duration_s": dur,
                           "skipped": f"fewer than {args.window} frames at {args.fps} fps"}
                    logger.info(f"{vid}: skipped ({D} frames)")
                else:
                    z = encode(bb, x[:T], dev).half().cpu()
                    assert z.shape == (T, *bb.latent_shape), z.shape
                    fl.write(z.numpy().tobytes())
                    fl.flush()
                    os.fsync(fl.fileno())
                    rec = {"video_id": vid, "start": rows, "n_frames": T, "duration_s": dur, "decoded_frames": D}
                    rows += T
                    nf += T
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
            recs.append(rec)
            nv += 1
            if nv % 25 == 0 or nv == len(todo):
                el = time.time() - t0
                logger.info(f"rank {args.rank}: {nv}/{len(todo)} videos, {nf} frames in {el:.0f}s "
                            f"({nf / max(el, 1e-6):.1f} fr/s), eta {el / nv * (len(todo) - nv) / 60:.1f} min")
    assert osp.getsize(lat) == rows * row_bytes
    idx = {"dataset": "animal_kingdom_video_grounding", "layout": "contiguous_per_video", "fps": args.fps,
           "image_size": 256, "job_dir": args.job_dir, "ckpt_path": bb.ckpt_path, "encoder_dtype": args.dtype,
           "storage_dtype": "float16", "flip": False, "latent_shape": list(bb.latent_shape), "n_frames": rows,
           "max_frames": args.max_frames, "rank": args.rank, "world": args.world, "n_videos": len(names),
           "window": args.window, "complete": len(recs) == len(names),
           "videos": [r for r in recs if "start" in r],
           "skipped": [r for r in recs if "skipped" in r],
           "failed": [{"video_id": r["video_id"], "error": r["failed"]} for r in recs if "failed" in r]}
    tmp = osp.join(d, "index.json.tmp")
    with open(tmp, "w") as fh:
        json.dump(idx, fh)
    os.replace(tmp, osp.join(d, "index.json"))
    logger.info(f"rank {args.rank}: wrote index ({len(idx['videos'])} videos, {rows} rows, "
                f"{rows * row_bytes / 1e9:.2f} GB, {len(idx['skipped'])} skipped, {len(idx['failed'])} failed)")


if __name__ == "__main__":
    main()
