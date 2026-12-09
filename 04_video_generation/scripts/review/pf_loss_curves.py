"""Loss curves for FrameNet-PF: overfit arms (1 clip, 10 clips) and the full-data run. Raw and weighted training terms + eval."""
import json, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = "/fs/gamma-projects/audio/aryanvib/ak_runs"
runs = {"1 clip (overfit)": f"{R}/pf_overfit/final_n1/log.jsonl", "10 clips (overfit)": f"{R}/pf_overfit/final_n10/log.jsonl",
        "full data (head-start run)": f"{R}/framenet_pf/log.jsonl"}
W = {"l1": 1.0, "lpips": 1.0, "lat": 0.1, "shape": 0.6, "mot": 0.001}
C = {"l1": "#C05621", "lpips": "#B7791F", "lat": "#2B6CB0", "shape": "#2F855A", "mot": "#805AD5", "loss": "#1A202C"}
LBL = {"l1": "pixel L1 (x1)", "lpips": "pixel LPIPS (x1)", "lat": "latent (x0.1)", "shape": "trajectory matrix (x0.6)", "mot": "consistency (x0.001)", "loss": "total"}


def ema(v, a=0.9):
    o, m = [], None
    for x in v:
        m = x if m is None else a * m + (1 - a) * x
        o.append(m)
    return np.array(o)


fig, ax = plt.subplots(3, 3, figsize=(18, 13))
for i, (name, path) in enumerate(runs.items()):
    tr, ev = {}, {}
    for line in open(path):
        d = json.loads(line)
        if "loss" in d:
            tr[d["step"]] = d
        if any(k.startswith("val_") for k in d):
            ev[d["step"]] = d
    s = np.array(sorted(tr))
    g = lambda k: np.array([tr[t].get(k, np.nan) for t in s])
    a = ax[i, 0]
    for k in ("loss", "l1", "lpips", "lat", "shape", "mot"):
        a.plot(s, ema(g(k) * (W.get(k, 1.0))), color=C[k], lw=2 if k == "loss" else 1.3, label=LBL[k])
    a.set_yscale("log"); a.set_title(f"{name}: weighted training-loss terms (log scale)"); a.set_xlabel("step"); a.grid(alpha=.3, which="both"); a.legend(fontsize=8)
    a = ax[i, 1]
    for k in ("l1", "lpips", "lat", "shape", "mot"):
        v = g(k)
        a.plot(s, ema(v / np.nanmax(v[:5])), color=C[k], label=LBL[k].split(" (")[0] + " (raw, / start)")
    a.set_title(f"{name}: each raw term relative to its start value"); a.set_xlabel("step"); a.set_ylim(0, 1.3); a.grid(alpha=.3); a.legend(fontsize=8)
    a = ax[i, 2]
    e = np.array(sorted(ev))
    if len(e):
        ge = lambda k: np.array([ev[t].get(k, np.nan) for t in e])
        a.plot(e, ge("val_lpips"), "o-", color=C["lpips"], label="decoded LPIPS vs real")
        if np.isfinite(ge("val_freeze_lpips")).any():
            a.plot(e, ge("val_freeze_lpips"), ":", color="#888", label="freeze LPIPS")
        if np.isfinite(ge("val_truth_lpips")).any():
            a.plot(e, ge("val_truth_lpips"), ":", color=C["lat"], label="decoded-truth LPIPS")
        a2 = a.twinx()
        a2.plot(e, ge("val_lat_move_ratio"), "s--", color=C["shape"], label="latent motion / real (right)")
        a2.plot(e, ge("val_pix_move_ratio"), "^--", color=C["mot"], label="pixel motion / real (right)")
        a2.axhline(1.0, color=C["shape"], lw=.8, alpha=.5); a2.set_ylim(0, 1.6)
        h1, l1 = a.get_legend_handles_labels(); h2, l2 = a2.get_legend_handles_labels(); a.legend(h1 + h2, l1 + l2, fontsize=8, loc="upper right")
        a.set_title(f"{name}: eval ({'trained clips' if 'overfit' in name else '151 val windows'})"); a.set_xlabel("step"); a.grid(alpha=.3)
fig.tight_layout(); fig.savefig(sys.argv[1], dpi=100); print("wrote", sys.argv[1])
