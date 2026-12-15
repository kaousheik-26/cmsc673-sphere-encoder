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
p.add_argument("--out", required=True)
p.add_argument("--n", type=int, default=200)
p.add_argument("--split", default="train")
p.add_argument("--seed", type=int, default=1)
p.add_argument("--top", type=int, default=30)
a = p.parse_args()
ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
ra = ck["args"]
LAT = ra["latent_dir"]
rows = list(csv.DictReader(open(ra["manifest"])))
starts = {}
for sh in sorted({r["shard"] for r in rows}):
    for v in json.load(open(osp.join(LAT, sh, "index.json")))["videos"]:
        starts[v["video_id"]] = v["start"]
pool = [r for r in rows if r["split"] == a.split and r["has_cut"] == "0" and r["has_jump"] == "0"]
pick = random.Random(a.seed).sample(pool, a.n)
wins = [{"video_id": r["video_id"], "shard": r["shard"], "offset": int(r["offset"]), "f0": int(r["offset"]) - starts[r["video_id"]], "split": a.split, "class": r["class"]} for r in pick]
out = osp.abspath(a.out)
os.makedirs(out, exist_ok=True)
wf = osp.join(out, "windows.json")
json.dump(wins, open(wf, "w"), indent=1)
rc.OVERFIT = wf
rc.render(ck, out, seed=0, per_strip=1, tag=a.split)
cls = {w["video_id"]: w["class"] for w in wins}
step = int(ck["step"])
ws = [w for r in json.load(open(osp.join(out, "index.json")))["renders"] if r["step"] == step for w in r["windows"]]
ws.sort(key=lambda w: w["lpips"] - w["freeze_lpips"])
print(f"{sum(w['lpips'] < w['freeze_lpips'] for w in ws)} of {len(ws)} clips beat freeze")
for w in ws[:a.top]:
    print(f"{w['video_id']}  lpips {w['lpips']:.3f}  freeze {w['freeze_lpips']:.3f}  dir {w['dir_deg']:.1f}  motion {w['motion_ratio']:.2f}  {w['clip']}  {cls.get(w['video_id'], '')}")
