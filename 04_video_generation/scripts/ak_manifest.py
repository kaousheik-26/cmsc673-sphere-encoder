"""Build manifest.csv + stats.json for the Animal Kingdom SE2 cache (split/class left empty).

The cache stores the 8 fps frames of each video as one contiguous block (scripts/ak_encode.py; frames of complete
33-frame windows counted from frame 0). Samples are defined HERE, no re-encoding needed to change them:
back-to-back non-overlapping windows of --window frames (default 33 = frame 0 + 32, a 4 s horizon) starting at
stored frame --offset (default 4 = skip the first 0.5 s, where many AK videos still show the previous shot or a
cross-fade). Window i covers stored frames [offset + i*W, offset + (i+1)*W), start_s = (offset + i*W) / fps; only
frames present in the store are used, so a trailing incomplete window is dropped. Videos with no complete window
are listed as skipped in stats.json.

manifest.csv columns: video_id, chunk_idx, start_s, split, class, n_frames, has_cut, shard, offset
  chunk_idx = window index i, n_frames = W; latents = rows [offset, offset + n_frames) of <dir>/<shard>/latents.f16
  (offset here is the absolute row in that shard). has_cut (chunk_idx 0 only, empty otherwise) = a PySceneDetect cut
  at time t with start_s < t < (offset + W) / fps, taken from the cut times in scenecuts.json (ak_scenecuts.py
  records every cut from 0 s up to its --seconds, so any span inside that range works).

  python 04_video_generation/scripts/ak_manifest.py [--offset 4] [--window 33] [--dir .../se2_base256_fps8]
"""
import argparse
import csv
import glob
import json
import os
import os.path as osp

COLS = ["video_id", "chunk_idx", "start_s", "split", "class", "n_frames", "has_cut", "shard", "offset"]
DEFAULT_DIR = "/fs/gamma-projects/audio/aryanvib/datasets/animal_kingdom/se2_base256_fps8"


def load_shards(d):
    shards = []
    for f in sorted(glob.glob(osp.join(d, "rank*", "index.json"))):
        idx = json.load(open(f))
        sz = osp.getsize(osp.join(osp.dirname(f), "latents.f16"))
        row_bytes = 2 * idx["latent_shape"][0] * idx["latent_shape"][1]
        assert sz == idx["n_frames"] * row_bytes, f"{f}: latents.f16 size {sz} != {idx['n_frames']} rows"
        assert idx.get("layout") == "contiguous_per_video", f"{f}: not a contiguous-per-video index"
        shards.append((osp.basename(osp.dirname(f)), idx))
    assert shards, f"no rank*/index.json under {d}"
    return shards


def load_scenecuts(path, t0, t1):
    sc = json.load(open(path))
    ok = sc["seconds"] >= t1 - 1e-6
    if not ok:
        print(f"WARNING: {path} only covers cuts up to {sc['seconds']} s but window 0 spans [{t0}, {t1}) s: has_cut "
              f"left empty; re-run scripts/ak_scenecuts.py --start {t0} --seconds {t1}")
    return sc, ok


def build_rows(d, window=33, offset=4, scenecuts_path=""):
    """Rows for every complete window; returns (rows, videos, no_window_videos, shards, scenecut_info)."""
    shards = load_shards(d)
    fps = shards[0][1]["fps"]
    t0, t1 = offset / fps, (offset + window) / fps
    sc, sc_ok = load_scenecuts(scenecuts_path or osp.join(d, "scenecuts.json"), t0, t1)
    rows, videos, nowin = [], {}, []
    for shard, idx in shards:
        for v in idx["videos"]:
            assert v["video_id"] not in videos, f"{v['video_id']} in two shards"
            videos[v["video_id"]] = dict(v, shard=shard)
            n = max(0, (v["n_frames"] - offset) // window)
            if n == 0:
                nowin.append(v["video_id"])
            for i in range(n):
                hc = ""
                if i == 0 and sc_ok and v["video_id"] in sc["videos"]:
                    hc = int(any(t0 < c < t1 for c in sc["videos"][v["video_id"]]["cuts_s"]))
                rows.append({"video_id": v["video_id"], "chunk_idx": i, "start_s": (offset + i * window) / fps,
                             "split": "", "class": "", "n_frames": window, "has_cut": hc, "shard": shard,
                             "offset": v["start"] + offset + i * window})
    rows.sort(key=lambda r: (r["video_id"], r["chunk_idx"]))
    info = {"file": scenecuts_path or "scenecuts.json", "covers_s": [0.0, sc["seconds"]], "window0_span_s": [t0, t1],
            "usable": sc_ok, "errors": sc.get("errors", [])}
    return rows, videos, sorted(nowin), shards, info


def write_csv(path, rows, cols):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dir", default=DEFAULT_DIR)
    p.add_argument("--window", type=int, default=33, help="frames per sample window (33 = frame 0 + 32 at 8 fps)")
    p.add_argument("--offset", type=int, default=4, help="first stored frame of window 0 (4 = skip 0.5 s at 8 fps)")
    p.add_argument("--scenecuts", default="")
    p.add_argument("--wall_time_s", type=float, default=None, help="encode wall time to record in stats.json")
    args = p.parse_args()
    rows, videos, nowin, shards, scinfo = build_rows(args.dir, args.window, args.offset, args.scenecuts)
    write_csv(osp.join(args.dir, "manifest.csv"), rows, COLS)
    probe = json.load(open(osp.join(args.dir, "probe.json")))
    meta = {k: shards[0][1][k] for k in ("fps", "image_size", "job_dir", "ckpt_path", "encoder_dtype",
                                          "storage_dtype", "flip", "latent_shape", "world", "max_frames", "window")}
    fps = meta["fps"]
    failed = [f for _, idx in shards for f in idx["failed"]]
    enc_skipped = [{"video_id": s["video_id"], "decoded_frames": s["decoded_frames"], "duration_s": s["duration_s"]}
                   for _, idx in shards for s in idx.get("skipped", [])]
    first = [r for r in rows if r["chunk_idx"] == 0]
    disk = sum(osp.getsize(osp.join(dp, x)) for dp, _, fs in os.walk(args.dir) for x in fs)
    nf = {v: x["n_frames"] for v, x in videos.items()}
    jpath = osp.join(args.dir, "jumpstats.json")
    stats = {
        "encoder": meta, "layout": "contiguous_per_video", "shards": [s for s, _ in shards],
        "incomplete_shards": [s for s, idx in shards if not idx["complete"]],
        "n_videos_total": probe["summary"]["n_files"], "n_videos_stored": len(videos),
        "n_frames_stored": sum(nf.values()),
        "n_frames_decoded": sum(x["decoded_frames"] for x in videos.values()) + sum(s["decoded_frames"] for s in enc_skipped),
        "window": args.window, "offset_frames": args.offset, "offset_s": args.offset / fps,
        "window0_span_s": scinfo["window0_span_s"], "n_windows": len(rows),
        "n_videos_with_windows": len({r["video_id"] for r in rows}),
        "skipped_at_encode": enc_skipped,
        "skipped_no_complete_window": [{"video_id": v, "n_frames_stored": nf[v]} for v in nowin],
        "n_videos_skipped": len(enc_skipped) + len(nowin),
        "n_failed": len(failed), "failed": failed,
        "first_windows": len(first), "first_windows_has_cut": sum(r["has_cut"] == 1 for r in first),
        "first_windows_has_cut_unknown": sum(r["has_cut"] == "" for r in first),
        "scenecuts": scinfo,
        "reference_windows": {
            "offset4_w33": sum(max(0, (n - 4) // 33) for n in nf.values()),
            "offset0_w33": sum(n // 33 for n in nf.values()),
            "offset0_w40_on_stored_frames": sum(n // 40 for n in nf.values()),
            "offset0_w40_on_all_decoded_frames": sum(x["decoded_frames"] // 40 for x in videos.values())},
        "first_frame_jump": json.load(open(jpath))["summary"] if osp.exists(jpath) else None,
        "probe_summary": {k: v for k, v in probe["summary"].items() if k != "errors"},
        "disk_bytes": disk, "disk_GB": disk / 1e9, "disk_GiB": disk / 2**30, "encode_wall_time_s": args.wall_time_s,
        "per_video": {v: {"duration_s": x["duration_s"], "n_frames_decoded": x["decoded_frames"],
                          "n_frames_stored": x["n_frames"], "shard": x["shard"], "start": x["start"],
                          "n_windows": max(0, (x["n_frames"] - args.offset) // args.window)}
                      for v, x in sorted(videos.items())},
    }
    if any(idx["window"] and idx["window"] != args.window for _, idx in shards):
        print(f"NOTE: the store keeps only frames of whole {meta['window']}-frame windows counted from frame 0; "
              f"--window {args.window} windows only see those frames")
    json.dump(stats, open(osp.join(args.dir, "stats.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in stats.items() if k not in ("per_video", "probe_summary", "encoder")}, indent=1))


if __name__ == "__main__":
    main()
