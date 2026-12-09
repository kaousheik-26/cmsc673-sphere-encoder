import argparse
import csv
import json
import os
import os.path as osp
import random
import sys

import torch

sys.path.insert(0, osp.dirname(osp.abspath(__file__)))
import ak_render_clips as rc

p = argparse.ArgumentParser()
p.add_argument("--ckpt", required=True)
p.add_argument("--media", required=True)
p.add_argument("--n", type=int, default=10)
p.add_argument("--splits", default="train,test")
p.add_argument("--seed", type=int, default=0)
a = p.parse_args()
ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
ra = ck["args"]
LAT = ra["latent_dir"]
rows = list(csv.DictReader(open(ra["manifest"])))
starts = {}
for sh in sorted({r["shard"] for r in rows}):
    for v in json.load(open(osp.join(LAT, sh, "index.json")))["videos"]:
        starts[v["video_id"]] = v["start"]
os.makedirs(a.media, exist_ok=True)
for split in a.splits.split(","):
    pool = [r for r in rows if r["split"] == split and r["has_cut"] == "0" and r["has_jump"] == "0"]
    pick = random.Random(0).sample(pool, a.n)
    wins = [{"video_id": r["video_id"], "shard": r["shard"], "offset": int(r["offset"]), "f0": int(r["offset"]) - starts[r["video_id"]], "split": split} for r in pick]
    wf = osp.join(a.media, f"{split}_windows.json")
    json.dump(wins, open(wf, "w"), indent=1)
    rc.OVERFIT = wf
    rc.render(ck, osp.join(osp.abspath(a.media), split), seed=a.seed, tag=split)
