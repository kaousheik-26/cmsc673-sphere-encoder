"""Apply the official Animal Kingdom split + class files to the SE2 window manifest.

  python 04_video_generation/scripts/ak_finalize.py --split split.json --vid_class vid_class.json [--offset 4] [--window 33] \
      [--dir /fs/gamma-projects/audio/aryanvib/datasets/animal_kingdom/se2_base256_fps8]

Rows are rebuilt from the shard indexes with --window frames per window starting at stored frame --offset (defaults
33 and 4: frame 0 + 32 at 8 fps, first 0.5 s skipped; same rules as scripts/ak_manifest.py), so both can change
without re-encoding.
(a) asserts no video ID is in more than one split, (b) fills split/class, (c) keep = train: every window,
val/test: chunk_idx 0 (the first window) only, (d) prints per-class window counts per split and has_cut counts for
val/test.
split.json:     {"train": [ids], "val": [ids], "test": [ids]}  (or {id: split}); ids with/without ".mp4" both ok.
vid_class.json: {id: class}  (class a string/int, or a list holding one unique value).
Writes (never touches manifest.csv):
  manifest_final.csv    kept rows only, same columns as manifest.csv (split/class filled)
  manifest_labeled.csv  every cached row with split/class filled + trailing `keep` column (0/1)
  finalize_report.json  the counts printed below
"""
import argparse
import csv
import json
import os.path as osp
import sys
from collections import Counter, defaultdict

sys.path.insert(0, osp.dirname(osp.abspath(__file__)))
from ak_manifest import COLS, build_rows  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--split", required=True)
p.add_argument("--vid_class", required=True)
p.add_argument("--dir", default="/fs/gamma-projects/audio/aryanvib/datasets/animal_kingdom/se2_base256_fps8")
p.add_argument("--window", type=int, default=33, help="frames per window")
p.add_argument("--offset", type=int, default=4, help="first stored frame of window 0 (4 = skip 0.5 s)")
p.add_argument("--scenecuts", default="")
args = p.parse_args()
SPLITS = ("train", "val", "test")


def norm(v):
    v = str(v).strip()
    return v[:-4] if v.lower().endswith(".mp4") else v


def load_split(path):
    j = json.load(open(path))
    alias = {"validation": "val", "valid": "val", "training": "train", "testing": "test"}
    lists = defaultdict(list)
    if all(isinstance(v, list) for v in j.values()):
        for s, ids in j.items():
            lists[alias.get(s.lower(), s.lower())] += [norm(i) for i in ids]
    else:
        for i, s in j.items():
            lists[alias.get(str(s).lower(), str(s).lower())].append(norm(i))
    unknown = set(lists) - set(SPLITS)
    assert not unknown, f"unexpected split names {unknown}"
    seen = {}
    for s in SPLITS:
        dup = [i for i, n in Counter(lists[s]).items() if n > 1]
        if dup:
            print(f"WARNING: {len(dup)} ids listed twice inside {s} (deduplicated), e.g. {dup[:5]}")
        for i in set(lists[s]):
            assert i not in seen, f"(a) video {i} is in both {seen[i]} and {s}"
            seen[i] = s
    print("(a) OK: no video ID is in more than one split; listed:", {s: len(set(lists[s])) for s in SPLITS})
    return seen


def load_class(path):
    out = {}
    for i, c in json.load(open(path)).items():
        if isinstance(c, list):
            u = sorted(set(map(str, c)))
            assert len(u) == 1, f"video {i} has several classes {u}"
            c = u[0]
        out[norm(i)] = str(c)
    return out


def main():
    split, cls = load_split(args.split), load_class(args.vid_class)
    rows, _, _, _, _ = build_rows(args.dir, args.window, args.offset, args.scenecuts)
    cols = COLS
    cached = {x["video_id"] for x in rows}
    for x in rows:  # (b) + (c)
        x["split"] = split.get(x["video_id"], "")
        x["class"] = cls.get(x["video_id"], "")
        s = x["split"]
        x["keep"] = int(s == "train" or (s in ("val", "test") and int(x["chunk_idx"]) == 0))
    kept = [x for x in rows if x["keep"]]
    missing = {s: sorted(i for i, t in split.items() if t == s and i not in cached) for s in SPLITS}
    no_class = sorted({x["video_id"] for x in kept if not x["class"]})
    classes = sorted({x["class"] for x in kept if x["class"]})
    table = {s: {c: 0 for c in classes} for s in SPLITS}
    vtable = {s: {c: set() for c in classes} for s in SPLITS}
    for x in kept:
        if x["class"]:
            table[x["split"]][x["class"]] += 1
            vtable[x["split"]][x["class"]].add(x["video_id"])
    cuts = {s: Counter(str(x["has_cut"]) for x in kept if x["split"] == s) for s in ("val", "test")}
    rep = {
        "window": args.window, "offset_frames": args.offset,
        "kept_chunks": {s: sum(x["split"] == s for x in kept) for s in SPLITS},
        "kept_videos": {s: len({x["video_id"] for x in kept if x["split"] == s}) for s in SPLITS},
        "listed_but_not_cached": {s: missing[s] for s in SPLITS},
        "cached_videos_in_no_split": len(cached - set(split)),
        "kept_videos_without_class": no_class,
        "classes": classes,
        "chunks_per_class_per_split": table,
        "videos_per_class_per_split": {s: {c: len(v) for c, v in d.items()} for s, d in vtable.items()},
        "has_cut": {s: {"has_cut=1": cuts[s].get("1", 0), "has_cut=0": cuts[s].get("0", 0),
                        "unknown": sum(n for k, n in cuts[s].items() if k not in ("0", "1"))} for s in cuts},
    }
    with open(osp.join(args.dir, "manifest_final.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(kept)
    with open(osp.join(args.dir, "manifest_labeled.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, cols + ["keep"])
        w.writeheader()
        w.writerows(rows)
    json.dump(rep, open(osp.join(args.dir, "finalize_report.json"), "w"), indent=1)

    print("(d) kept chunks per class per split:")
    print(f"{'class':<24}" + "".join(f"{s:>9}" for s in SPLITS))
    for c in classes:
        print(f"{c:<24}" + "".join(f"{table[s][c]:>9}" for s in SPLITS))
    print(f"{'TOTAL':<24}" + "".join(f"{rep['kept_chunks'][s]:>9}" for s in SPLITS))
    print("kept videos:", rep["kept_videos"])
    print("has_cut (first window span) val/test:", rep["has_cut"])
    for s in SPLITS:
        if missing[s]:
            print(f"WARNING: {len(missing[s])} {s} videos listed but with no window in the cache (skipped at encode, or no complete window after --offset): {missing[s][:10]}")
    if no_class:
        print(f"WARNING: {len(no_class)} kept videos have no class, e.g. {no_class[:10]}")
    print("cached videos in no split (dropped):", rep["cached_videos_in_no_split"])
    print("wrote manifest_final.csv, manifest_labeled.csv, finalize_report.json in", args.dir)


if __name__ == "__main__":
    main()
