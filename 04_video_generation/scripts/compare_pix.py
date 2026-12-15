"""Paired comparison of decoded-rollout metrics between models (same clips, same seeds), with a clip bootstrap CI.

  python 04_video_generation/scripts/compare_pix.py --a A_s0=workspace/runs/ff/cmp/A_s0 A_s1=... --b C_s0=... C_s1=... --cfg ff_g1_t1 --out cmp.json
Each dir holds results.json from eval_frameflow.py (decoded section with per_clip). Seeds within a group are averaged
per clip before differencing. Lower LPIPS is better; flicker and motion are reported against the real video.
"""
import argparse
import json
import os.path as osp

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--a", nargs="+", required=True)
p.add_argument("--b", nargs="+", required=True)
p.add_argument("--cfg", nargs="+", default=["ff_g1_t1"])
p.add_argument("--variant", default="p0a0")
p.add_argument("--boot", type=int, default=10000)
p.add_argument("--out", default="")
args = p.parse_args()


def load(specs, cfg):
    per, summ = {}, []
    for s in specs:
        name, d = s.split("=", 1)
        D = json.load(open(osp.join(d, "results.json")))["decoded"]
        r = D[f"{cfg}|{args.variant}"]
        summ.append({"name": name, "lpips": r["lpips"], "best": r["lpips_best"], "flicker": r["pix_flicker"], "move_ratio": r["pix_move_ratio"],
                     "truth_lpips": D["truth"]["lpips"], "real_flicker": D["real"]["pix_flicker"]})
        for c in r["per_clip"]:
            per.setdefault(c["clip"], []).append(c)
    clips = sorted(per)
    M = {k: np.array([np.mean([c[k] for c in per[cl]]) for cl in clips]) for k in ("lpips", "best", "flicker")}
    return clips, M, summ


rng = np.random.default_rng(0)
out = {}
for cfg in args.cfg:
    ca, A, sa = load(args.a, cfg)
    cb, B, sb = load(args.b, cfg)
    assert ca == cb, "clip sets differ"
    res = {"clips": len(ca), "a": sa, "b": sb}
    for k in ("lpips", "best", "flicker"):
        d = B[k] - A[k]
        bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(args.boot)])
        res[k] = {"a": float(A[k].mean()), "b": float(B[k].mean()), "diff": float(d.mean()), "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                  "b_better_frac": float((d < 0).mean())}
        print(f"{cfg:14s} {k:8s} A {A[k].mean():.4f}  B {B[k].mean():.4f}  B-A {d.mean():+.4f}  95% CI [{res[k]['ci95'][0]:+.4f}, {res[k]['ci95'][1]:+.4f}]  "
              f"B better on {100 * (d < 0).mean():.0f}% of {len(d)} clips")
    for g, s in (("A", sa), ("B", sb)):
        for r in s:
            print(f"  {g} {r['name']:8s} lpips {r['lpips']:.4f} best {r['best']:.4f} flicker {r['flicker']:.4f} (real {r['real_flicker']:.4f}) "
                  f"move {r['move_ratio']:.3f} truth-lpips {r['truth_lpips']:.4f}")
    out[cfg] = res
if args.out:
    json.dump(out, open(args.out, "w"), indent=1)
