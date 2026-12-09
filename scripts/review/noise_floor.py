"""Noise floor of the val comparisons behind the 'learnings' (reviewer concern 3).

Paired differences of per-clip decoded metrics (19 HorseRiding val clips, groups 08-10) between two runs, with
(a) a clip bootstrap and (b) a scene (group) bootstrap that resamples whole groups, plus a seed-to-seed difference
for the same recipe as a direct noise reference. 10,000 resamples. Writes JSON + markdown table.
"""
import json
import re

import numpy as np

R = "workspace/runs/ff"
CFG = {"raw": "ff_g1_t1|p0a0", "sel": "ff_g1.25_t0.5|p0a0"}


def load(run):
    base = f"{R}/cmpK/{run}" if run.startswith("K_") else f"{R}/cmp/{run}"
    D = json.load(open(f"{base}/results.json"))["decoded"]
    out = {}
    for c, key in CFG.items():
        if key in D:
            out[c] = {r["clip"]: r for r in D[key]["per_clip"]}
    return out


def group(clip):
    return int(re.search(r"_g(\d+)_", clip).group(1))


def boot(diff, groups, n=10000, seed=0):
    rng = np.random.default_rng(seed)
    d = np.asarray(diff)
    clip = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    G = sorted(set(groups))
    idx = {g: np.where(np.asarray(groups) == g)[0] for g in G}
    sc = []
    for _ in range(n):
        pick = rng.choice(G, len(G))
        sc.append(np.concatenate([d[idx[g]] for g in pick]).mean())
    sc = np.asarray(sc)
    return {"mean": float(d.mean()), "clip_ci": [float(np.percentile(clip, 2.5)), float(np.percentile(clip, 97.5))],
            "scene_ci": [float(np.percentile(sc, 2.5)), float(np.percentile(sc, 97.5))], "frac_better": float((d < 0).mean()), "n": len(d)}


PAIRS = [  # (label, finding, new run, reference run, config)
    ("searched vs encoder targets", "L5", "C_s0", "A_s0", "raw"),
    ("searched vs encoder targets", "L5", "C_s0", "A_s0", "sel"),
    ("searched FT-from-A vs encoder", "L5", "C_ftA", "A_s0", "sel"),
    ("smoothed-no-search vs encoder", "L5/S", "S_s0", "A_s0", "raw"),
    ("pretrain->FT vs HR-only", "L4", "ft_pre_aug0_20k", "A_s0", "sel"),
    ("consistency w4 vs w0", "L7", "K_c4", "K_c0", "raw"),
    ("consistency w1 vs w0", "L7", "K_c1", "K_c0", "raw"),
    ("consistency w4 vs w1", "L7", "K_c4", "K_c1", "raw"),
    ("consistency w4 vs w0", "L7", "K_c4", "K_c0", "sel"),
    ("SEED NOISE: A seed1 vs seed0", "ref", "hr_p1_aug0_s1", "A_s0", "sel"),
    ("SEED NOISE: C seed1 vs seed0", "ref", "C_s1", "C_s0", "raw"),
    ("SEED NOISE: C_ftA seed1 vs seed0", "ref", "C_ftA_s1", "C_ftA", "sel"),
]

rows = []
for label, fid, a, b, c in PAIRS:
    A, B = load(a), load(b)
    if c not in A or c not in B:
        continue
    clips = sorted(set(A[c]) & set(B[c]))
    for metric in ("best", "lpips", "flicker"):
        d = [A[c][k][metric] - B[c][k][metric] for k in clips]
        r = boot(d, [group(k) for k in clips]) | {"label": label, "finding": fid, "new": a, "ref": b, "cfg": c, "metric": metric}
        rows.append(r)

json.dump(rows, open("_setup/ucf/paper/review/D_noise_floor.json", "w"), indent=1)
lines = ["| Finding | Comparison (new − ref) | Sampler | Metric | Δ mean | 95% CI, clip bootstrap | 95% CI, scene bootstrap | Clips improved |", "|---|---|---|---|---|---|---|---|"]
for r in rows:
    if r["metric"] == "flicker":
        continue
    sig = lambda ci: "**excludes 0**" if (ci[0] > 0 or ci[1] < 0) else "includes 0"
    lines.append(f"| {r['finding']} | {r['label']} ({r['new']} − {r['ref']}) | {r['cfg']} | {'best-of-8 LPIPS' if r['metric'] == 'best' else 'LPIPS'} | {r['mean']:+.4f} | "
                 f"[{r['clip_ci'][0]:+.4f}, {r['clip_ci'][1]:+.4f}] {sig(r['clip_ci'])} | [{r['scene_ci'][0]:+.4f}, {r['scene_ci'][1]:+.4f}] {sig(r['scene_ci'])} | {100 * r['frac_better']:.0f}% |")
open("_setup/ucf/paper/review/D_noise_floor.md", "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
