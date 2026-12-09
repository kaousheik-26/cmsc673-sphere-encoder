"""Seeded video-level split for Animal Kingdom (our own; the user's split.json was never provided).

Eligible val/test videos: window 0 is clean (has_jump == 0 and PySceneDetect has_cut == 0). Draw 151 val + 150 test from
those with seed 0; every other video with >= 1 clean window is train. Writes split.json ({"train": [...], "val": [...],
"test": [...]}) and manifest_final.csv (train: all clean windows; val/test: window 0 only) with a split column.
"""
import csv, json, random, os.path as osp
B = "/fs/gamma-projects/audio/aryanvib/datasets/animal_kingdom/se2_base256_fps8"
rows = list(csv.DictReader(open(osp.join(B, "manifest_cuts.csv"))))
by = {}
for r in rows:
    by.setdefault(r["video_id"], []).append(r)
ok0 = sorted(v for v, rs in by.items() if any(r["chunk_idx"] == "0" and r["has_jump"] == "0" and r.get("has_cut", "") == "0" for r in rs))
rng = random.Random(0)
pick = rng.sample(ok0, 301)
val, test = sorted(pick[:151]), sorted(pick[151:])
vt = set(val) | set(test)
train = sorted(v for v, rs in by.items() if v not in vt and any(r["has_jump"] == "0" for r in rs))
assert not (set(train) & vt) and not (set(val) & set(test))
json.dump({"train": train, "val": val, "test": test, "note": "seed-0 video-level split, 2026-11-29; val/test drawn from videos with a clean window 0"},
          open(osp.join(B, "split.json"), "w"), indent=1)
out = []
for v, rs in by.items():
    s = "train" if v in set(train) else "val" if v in set(val) else "test" if v in set(test) else None
    if s is None:
        continue
    for r in rs:
        if r["has_jump"] != "0":
            continue
        if s != "train" and r["chunk_idx"] != "0":
            continue
        out.append(r | {"split": s})
with open(osp.join(B, "manifest_final.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(out[0].keys())); w.writeheader(); w.writerows(out)
from collections import Counter
c = Counter(r["split"] for r in out)
print(f"eligible clean-window-0 videos {len(ok0)}; videos train {len(train)} val {len(val)} test {len(test)}; windows {dict(c)}")
