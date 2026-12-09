"""Flag every manifest window that contains a shot change / transition, from the stored SE2 latents (one pass per video).

Per video: all frame-to-frame latent steps (GPU); a window (33 frames, 32 steps) is flagged if any step inside it exceeds
max(3 x the video's median step, 15 deg). --rank R processes shard rank{R} and writes windowcuts_rank{R}.json;
--merge writes manifest_cuts.csv = manifest.csv + max_step_deg, video_median_step_deg, has_jump.
"""
import argparse, csv, json, os, os.path as osp
import numpy as np, torch
from spherevideo.baselines import geo_deg
B = "/fs/gamma-projects/audio/aryanvib/datasets/animal_kingdom/se2_base256_fps8"
p = argparse.ArgumentParser(); p.add_argument("--rank", type=int, default=-1); p.add_argument("--merge", type=int, default=0)
a = p.parse_args()
if not a.merge:
    d = osp.join(B, f"rank{a.rank}"); n = os.path.getsize(osp.join(d, "latents.f16")) // (256 * 384 * 2)
    mm = np.memmap(osp.join(d, "latents.f16"), dtype=np.float16, mode="r", shape=(n, 256, 384))
    res = {}
    for v in json.load(open(osp.join(d, "index.json")))["videos"]:
        st, nf = v["start"], v["n_frames"]
        steps = []
        for i in range(0, nf - 1, 256):  # chunked, overlapping by one frame
            Z = torch.from_numpy(np.array(mm[st + i:st + min(nf, i + 257)])).cuda().float()
            steps.append(geo_deg(Z[:-1], Z[1:]).cpu())
        s = torch.cat(steps).numpy() if steps else np.zeros(0)
        res[v["video_id"]] = {"start": st, "steps": [round(float(x), 2) for x in s]}
    json.dump(res, open(osp.join(B, f"windowcuts_rank{a.rank}.json"), "w"))
    print("rank", a.rank, "videos", len(res))
else:
    S = {}
    for r in range(4):
        for vid, v in json.load(open(osp.join(B, f"windowcuts_rank{r}.json"))).items():
            S[vid] = v
    rows = list(csv.DictReader(open(osp.join(B, "manifest.csv"))))
    out, nj = [], 0
    for row in rows:
        v = S[row["video_id"]]; steps = np.array(v["steps"]); med = float(np.median(steps)) if len(steps) else 0.0
        i0 = int(row["offset"]) - v["start"]  # first frame of the window within the video's block
        ws = steps[i0:i0 + int(row["n_frames"]) - 1]
        mx = float(ws.max()) if len(ws) else 0.0
        j = int(mx > max(3 * med, 15.0)); nj += j
        out.append(row | {"max_step_deg": round(mx, 2), "video_median_step_deg": round(med, 2), "has_jump": j})
    with open(osp.join(B, "manifest_cuts.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0].keys())); w.writeheader(); w.writerows(out)
    w0 = [o for o in out if int(o["chunk_idx"]) == 0 and str(o.get("has_cut", "")) in ("0", "1")]
    both = sum(1 for o in w0 if int(o["has_cut"]) == 1 and o["has_jump"] == 1); cutn = sum(1 for o in w0 if int(o["has_cut"]) == 1)
    agree = sum(1 for o in w0 if int(o["has_cut"]) == o["has_jump"])
    print(f"windows {len(out)}; with jump {nj} ({100*nj/len(out):.1f}%); clean {len(out)-nj}; videos with >=1 clean window "
          f"{len({o['video_id'] for o in out if o['has_jump']==0})}; window-0 vs PySceneDetect: agree {agree}/{len(w0)}, "
          f"scenedetect cuts also flagged by latent jump {both}/{cutn}")
