"""Extract still frames from UCF-101 into SE2's ListDataset format (train.json / val.json / test.json).

Groups follow the video splits: train = official split-1 train side minus val groups (11-25), val = groups 08-10,
test = official test groups (01-07). Frames are spread uniformly over each clip, saved as JPEG at native resolution
(the SE2 loader does its own resize + crop). class_id = --class_id for every frame (1000 = the ImageNet model's
null class, which is how the video pipeline decodes).

  python 04_video_generation/scripts/ucf101_frames.py --out workspace/datasets/ucf101_frames --per_clip 6 --val_per_clip 2
"""
import argparse
import json
import os
import os.path as osp
import subprocess
from multiprocessing import Pool

from spherevideo.ucf101 import assign_split, list_clips

p = argparse.ArgumentParser()
p.add_argument("--root", default="workspace/datasets/ucf101")
p.add_argument("--out", default="workspace/datasets/ucf101_frames")
p.add_argument("--per_clip", type=int, default=6)
p.add_argument("--val_per_clip", type=int, default=2)
p.add_argument("--test_per_clip", type=int, default=0, help="0 = no test frames")
p.add_argument("--class_id", type=int, default=1000)
p.add_argument("--workers", type=int, default=12)
p.add_argument("--quality", type=int, default=2, help="ffmpeg -q:v (2 = high quality JPEG)")
args = p.parse_args()


def duration(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path],
                         capture_output=True, text=True).stdout.strip()
    return float(out) if out else 0.0


def job(item):
    c, split, k = item
    src = osp.join(args.root, "UCF-101", c["rel"])
    stem = osp.basename(c["rel"])[:-4]
    d = osp.join(args.out, "frames", split, c["cls"])
    os.makedirs(d, exist_ok=True)
    dur = max(duration(src), 0.1)
    outs = []
    for i in range(k):
        t = (i + 0.5) / k * dur
        f = osp.join(d, f"{stem}_f{i}.jpg")
        if not osp.exists(f):
            subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-threads", "1", "-ss", f"{t:.3f}", "-i", src, "-frames:v", "1",
                            "-q:v", str(args.quality), f, "-y"], check=False)
        if osp.exists(f) and osp.getsize(f) > 0:
            outs.append(osp.relpath(f, args.out))
    return split, c["cls"], outs


def main():
    clips = list_clips(args.root)
    splits = assign_split(clips, args.root)
    per = {"train": args.per_clip, "val": args.val_per_clip, "test": args.test_per_clip}
    items = [(c, s, per[s]) for c, s in zip(clips, splits) if per[s] > 0]
    print(f"{len(items)} clips -> frames", {s: sum(1 for _, x, _ in items if x == s) for s in per})
    rows = {s: [] for s in per}
    with Pool(args.workers) as pool:
        for n, (s, cls, outs) in enumerate(pool.imap_unordered(job, items, chunksize=8)):
            rows[s] += [{"image_path": o, "class_id": args.class_id, "class_name": cls, "is_absolute_path": False} for o in outs]
            if n % 1000 == 0:
                print(n, flush=True)
    for s, r in rows.items():
        if r:
            r.sort(key=lambda x: x["image_path"])
            with open(osp.join(args.out, f"{s}.json"), "w") as fh:
                fh.write("\n".join(json.dumps(x) for x in r) + "\n")
            print(s, len(r), "frames")


if __name__ == "__main__":
    main()
