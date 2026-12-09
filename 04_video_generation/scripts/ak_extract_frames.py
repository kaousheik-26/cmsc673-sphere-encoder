"""Build the Animal Kingdom real-frame JPEG cache that matches the SE2 latent cache row for row.

For every video in <latents>/rank*/index.json: decode exactly its n_frames stored 8 fps frames with the SAME
preprocessing as scripts/ak_encode.py (spherevideo.ucf101.read_clip, fps=8, size=256, max_frames=n_frames) and save
<out>/<VIDEO_ID>/<j:05d>.jpg (j = frame within the video block = latent row start + j). JPEG via PIL, q95,
subsampling 4:4:4 by default. Read back with scripts/ak_frames.py.

Sharded by sorted video id (videos[rank::world]); resumable: a video is written to <out>/.tmp/<VIDEO_ID>.r<rank>
and renamed into place when complete, and videos whose folder already holds n_frames files are skipped.
Aborts if the projected total size exceeds --max_gb.

  python 04_video_generation/scripts/ak_extract_frames.py --rank 0 --world 3 --workers 4
"""
import argparse
import glob
import json
import logging
import os
import os.path as osp
import shutil
import sys
import time
from multiprocessing import Pool

import numpy as np
from PIL import Image

sys.path.insert(0, osp.dirname(osp.dirname(osp.abspath(__file__))))
from spherevideo.ucf101 import read_clip  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger(__name__)

AK = "/fs/gamma-projects/audio/aryanvib/datasets/animal_kingdom"
p = argparse.ArgumentParser()
p.add_argument("--root", default=f"{AK}/dataset")
p.add_argument("--latents", default=f"{AK}/se2_base256_fps8")
p.add_argument("--out", default=f"{AK}/frames256_fps8")
p.add_argument("--quality", type=int, default=95)
p.add_argument("--subsampling", type=int, default=0, help="PIL JPEG subsampling: 0 = 4:4:4, 2 = 4:2:0")
p.add_argument("--workers", type=int, default=4)
p.add_argument("--limit", type=int, default=0, help="only the first N videos of this rank (smoke test)")
p.add_argument("--max_gb", type=float, default=40.0)
p.add_argument("--rank", type=int, default=0)
p.add_argument("--world", type=int, default=1)
args = p.parse_args()


def all_videos():
    vids = []
    for f in sorted(glob.glob(osp.join(args.latents, "rank*", "index.json"))):
        idx = json.load(open(f))
        shard = osp.basename(osp.dirname(f))
        vids += [(v["video_id"], int(v["n_frames"]), shard, int(v["start"])) for v in idx["videos"]]
    return sorted(vids)


def is_done(vid, n):
    d = osp.join(args.out, vid)
    return osp.isdir(d) and len(os.listdir(d)) == n


def work(item):
    vid, n = item[0], item[1]
    t0 = time.time()
    x = read_clip(osp.join(args.root, f"{vid}.mp4"), 8.0, 256, max_frames=n)  # uint8 [T, 3, 256, 256]
    if x.shape[0] != n:
        return vid, 0, 0, f"decoded {x.shape[0]} frames, expected {n}"
    a = x.permute(0, 2, 3, 1).numpy()
    tmp = osp.join(args.out, ".tmp", f"{vid}.r{args.rank}")
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    nb = 0
    for j in range(n):
        fp = osp.join(tmp, f"{j:05d}.jpg")
        Image.fromarray(np.ascontiguousarray(a[j])).save(fp, quality=args.quality, subsampling=args.subsampling)
        nb += osp.getsize(fp)
    dst = osp.join(args.out, vid)
    if osp.isdir(dst):  # incomplete leftover from an older layout / crash: replace
        shutil.rmtree(dst)
    os.rename(tmp, dst)
    return vid, n, nb, f"{time.time() - t0:.1f}s"


def main():
    os.makedirs(osp.join(args.out, ".tmp"), exist_ok=True)
    vids = all_videos()
    total_frames = sum(v[1] for v in vids)
    mine = vids[args.rank::args.world]
    if args.limit:
        mine = mine[: args.limit]
    todo = [v for v in mine if not is_done(v[0], v[1])]
    logger.info(f"rank {args.rank}/{args.world}: {len(vids)} videos / {total_frames} frames overall; "
                f"{len(mine)} mine, {len(mine) - len(todo)} done, {len(todo)} to go")
    t0, nf, nbytes, nv, fails = time.time(), 0, 0, 0, []
    with Pool(args.workers) as pool:
        for vid, n, nb, msg in pool.imap_unordered(work, todo):
            nv += 1
            if n == 0:
                fails.append((vid, msg))
                logger.warning(f"{vid}: FAILED {msg}")
                continue
            nf += n
            nbytes += nb
            if nf >= 30000 and nbytes / nf * total_frames / 1e9 > args.max_gb:
                logger.error(f"projected size {nbytes / nf * total_frames / 1e9:.1f} GB > {args.max_gb} GB: abort")
                pool.terminate()
                sys.exit(2)
            if nv % 50 == 0 or nv == len(todo):
                el = time.time() - t0
                logger.info(f"rank {args.rank}: {nv}/{len(todo)} videos, {nf} frames, {nbytes / 1e9:.2f} GB in "
                            f"{el:.0f}s ({nf / max(el, 1e-6):.0f} fr/s, {nbytes / max(nf, 1) / 1e3:.1f} KB/fr, "
                            f"projected total {nbytes / max(nf, 1) * total_frames / 1e9:.1f} GB), "
                            f"eta {el / nv * (len(todo) - nv) / 60:.1f} min")
    logger.info(f"rank {args.rank}: DONE {nv} videos, {nf} frames, {nbytes / 1e9:.2f} GB, {len(fails)} failed "
                f"in {time.time() - t0:.0f}s")
    for vid, msg in fails:
        logger.info(f"  failed {vid}: {msg}")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
