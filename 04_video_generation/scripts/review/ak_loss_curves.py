"""Loss curves of the two AK big runs from their log.jsonl: weighted training-loss terms + validation metrics."""
import json, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = "/fs/gamma-projects/audio/aryanvib/ak_runs"
OUT = sys.argv[1]
LAM, MU = 0.3, 1.0
runs = {"FrameNet-ST": f"{R}/framenet_st/log.jsonl", "FrameFlow-ST": f"{R}/frameflow_st/log.jsonl"}
C = {"sphere": "#2B6CB0", "motion": "#2F855A", "l1": "#C05621", "lpips": "#B7791F", "total": "#1A202C"}


def ema(v, a=0.97):
    out, m = [], None
    for x in v:
        m = x if m is None else a * m + (1 - a) * x
        out.append(m)
    return np.array(out)


fig, ax = plt.subplots(2, 3, figsize=(17, 9.5))
for i, (name, path) in enumerate(runs.items()):
    tr, va = {}, {}
    for line in open(path):
        d = json.loads(line)
        if "loss" in d:
            tr[d["step"]] = d  # last write per step wins (resumes re-log a few steps)
        if "val_lpips" in d:
            va[d["step"]] = d
    s = np.array(sorted(tr))
    g = lambda k: np.array([tr[t][k] for t in s])
    a0 = ax[i, 0]
    a0.plot(s, ema(g("loss")), color=C["total"], lw=2, label="total (logged)")
    a0.plot(s, ema(g("sphere")), color=C["sphere"], label="sphere  ‖ŷ−y‖²")
    a0.plot(s, ema(MU * g("motion")), color=C["motion"], label=f"motion × μ={MU:g}")
    a0.plot(s, ema(LAM * g("l1")), color=C["l1"], label=f"L1 × λ={LAM:g}" + (" (× τ in total)" if "Flow" in name else ""))
    a0.plot(s, ema(LAM * g("lpips")), color=C["lpips"], label=f"LPIPS × λ={LAM:g}" + (" (× τ in total)" if "Flow" in name else ""))
    a0.set_title(f"{name}: training loss terms (weighted, EMA-smoothed)")
    a0.set_xlabel("step"); a0.set_ylim(bottom=0); a0.grid(alpha=0.3); a0.legend(fontsize=8)
    if "Flow" in name:
        a0.text(0.02, 0.02, "flow terms are averaged over random noise levels τ\n(high τ ≈ copy the input → small); not comparable to FrameNet",
                transform=a0.transAxes, fontsize=8, color="#555")
    v = np.array(sorted(va))
    gv = lambda k: np.array([va[t].get(k, np.nan) for t in v])
    a1 = ax[i, 1]
    a1.plot(v, gv("val_lpips"), "o-", color=C["sphere"], label="model")
    fz = gv("base_freeze_lpips"); tt = gv("base_truth_lpips")
    if np.isfinite(fz).any():
        a1.axhline(np.nanmean(fz), color="#888", ls="--", label=f"freeze {np.nanmean(fz):.3f}")
    if np.isfinite(tt).any():
        a1.axhline(np.nanmean(tt), color="#2F855A", ls=":", label=f"decoded truth {np.nanmean(tt):.3f}")
    a1.set_title(f"{name}: val LPIPS vs real (151 windows)"); a1.set_xlabel("step"); a1.grid(alpha=0.3); a1.legend(fontsize=8)
    a2 = ax[i, 2]
    a2.plot(v, gv("val_pix_move_ratio"), "o-", color=C["motion"], label="pixel motion / real")
    a2.axhline(1.0, color="#2F855A", ls=":", lw=1)
    a2.set_ylim(0, 1.2); a2.set_xlabel("step"); a2.grid(alpha=0.3)
    a3 = a2.twinx()
    a3.plot(v, gv("val_fd_dino"), "s--", color="#805AD5", label="FD-DINO (right)")
    fzf = gv("base_freeze_fd_dino")
    if np.isfinite(fzf).any():
        a3.axhline(np.nanmean(fzf), color="#805AD5", ls=":", lw=1)
    a2.set_title(f"{name}: val motion and FD-DINO (dotted: real motion 1.0, freeze FD)")
    h1, l1 = a2.get_legend_handles_labels(); h2, l2 = a3.get_legend_handles_labels()
    a2.legend(h1 + h2, l1 + l2, fontsize=8, loc="lower right")
fig.tight_layout()
fig.savefig(OUT, dpi=110)
print("wrote", OUT)
