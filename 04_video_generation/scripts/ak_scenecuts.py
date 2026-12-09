"""PySceneDetect (ContentDetector, default threshold) on [--start, --seconds) of every Animal Kingdom video -> has_cut
for window 0. Default 0.5-4.625 s = the span of window 0 in the manifest (offset 4 frames, 33 frames, 8 fps).
Detection runs from 0 s (a seek would blind the first min_scene_len = 15 frames after --start); has_cut = any cut with
--start < t < --seconds (a cut exactly at --start means window 0 begins on the new shot). cuts_s lists all cuts in
[0, --seconds) so the span can be re-thresholded without re-running.

Runs on the original video (native 30 fps, 640x360), not on the 8 fps / 256 px frames. Resumable via a jsonl log.
Needs scenedetect + opencv on PYTHONPATH (pip --target /fs/nexus-scratch/aryanvib/pylibs/scenedetect).

  python 04_video_generation/scripts/ak_scenecuts.py --root <.../animal_kingdom/dataset> --out <.../se2_base256_fps8/scenecuts.json> --start 0.5 --seconds 4.625 --workers 3
"""
import argparse
import json
import os
import os.path as osp
from multiprocessing import Pool

p = argparse.ArgumentParser()
p.add_argument("--root", required=True)
p.add_argument("--out", required=True)
p.add_argument("--workers", type=int, default=3)
p.add_argument("--start", type=float, default=0.5, help="span start (s)")
p.add_argument("--seconds", type=float, default=4.625, help="span end (s)")
p.add_argument("--limit", type=int, default=0)
args = p.parse_args()


def detect(name):
    import cv2
    cv2.setNumThreads(1)
    from scenedetect import ContentDetector, SceneManager, open_video
    vid = osp.splitext(name)[0]
    try:
        v = open_video(osp.join(args.root, name), backend="opencv")
        sm = SceneManager()
        sm.add_detector(ContentDetector())  # default threshold 27, min_scene_len 15 frames
        sm.detect_scenes(v, end_time=float(args.seconds))
        scenes = sm.get_scene_list()
        cuts = [round(float(s[0].seconds), 3) for s in scenes[1:]]
        return {"video_id": vid, "has_cut": int(any(args.start < c < args.seconds for c in cuts)), "cuts_s": cuts}
    except Exception as e:  # noqa: BLE001
        return {"video_id": vid, "error": repr(e)[:300]}


def main():
    names = sorted(f for f in os.listdir(args.root) if f.endswith(".mp4"))
    if args.limit:
        names = names[: args.limit]
    log = args.out + ".jsonl"
    done = {}
    if osp.exists(log):
        for line in open(log):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "error" not in r:
                done[r["video_id"]] = r
    todo = [n for n in names if osp.splitext(n)[0] not in done]
    print(f"{len(done)} done, {len(todo)} to go", flush=True)
    with open(log, "a") as fh, Pool(args.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(detect, todo, chunksize=4)):
            fh.write(json.dumps(r) + "\n")
            fh.flush()
            if "error" not in r:
                done[r["video_id"]] = r
            else:
                print("ERR", r, flush=True)
            if i % 500 == 0:
                print(f"{i}/{len(todo)}", flush=True)
    res = {k: done[k] for k in sorted(done)}
    errs = [osp.splitext(n)[0] for n in names if osp.splitext(n)[0] not in done]
    json.dump({"detector": "ContentDetector(threshold=27.0, min_scene_len=15) default", "start": args.start, "seconds": args.seconds,
               "n": len(res), "n_has_cut": sum(r["has_cut"] for r in res.values()), "errors": errs, "videos": res},
              open(args.out, "w"))
    print(f"wrote {args.out}: {len(res)} videos, {sum(r['has_cut'] for r in res.values())} with a cut in "
          f"[{args.start}, {args.seconds}) s, {len(errs)} errors", flush=True)


if __name__ == "__main__":
    main()
