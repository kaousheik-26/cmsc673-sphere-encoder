import json, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
R = {"main (angle median 57°)": "/fs/gamma-projects/audio/aryanvib/ak_runs/joint_wv17/log.jsonl",
}
C = {"main (angle median 57°)": "#2f6b4f", "variant (median 45°)": "#b5651d"}
INK, MUTED, GRID = "#17212b", "#5a6775", "#e6eaef"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#c9d0d8", "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.titleweight": "bold", "axes.titlecolor": INK})
fig, ax = plt.subplots(1, 3, figsize=(17, 4.8))
ref = None
for name, p in R.items():
    rows = [json.loads(l) for l in open(p)]
    E = [r for r in rows if "train_lpips" in r and r["samples"] > 0]
    L = [r for r in rows if "loss" in r]
    x = [r["samples"] / 64 / 1000 for r in E]
    ax[0].plot(x, [r["val_lpips"] for r in E], "-o", ms=3.5, lw=2, color=C[name], label=f"{name}: val")
    ax[0].plot(x, [r["train_lpips"] for r in E], "--o", ms=3, lw=1.4, color=C[name], alpha=0.75, label=f"{name}: train")
    ax[1].plot(x, [r["val_motion_ratio"] for r in E], "-o", ms=3.5, lw=2, color=C[name], label=name)
    xl = [r["samples"] / 64 / 1000 for r in L][::5]
    ax[2].plot(xl, [r["loss"] for r in L][::5], lw=1.2, color=C[name], label=name)
    if ref is None:
        ref = E[-1]
for v, lab, st in ((ref["val_freeze_lpips"], "val: standing still", "-"), (ref["train_freeze_lpips"], "train: standing still", "--"),
                   (ref["val_truth_lpips"], "val: floor (decoded truth)", ":"), (ref["train_truth_lpips"], "train: floor", ":")):
    ax[0].axhline(v, color="#8a948d", ls=st, lw=1.2)
    ax[0].annotate(lab, (0, v), xytext=(2, 3), textcoords="offset points", fontsize=8, color=MUTED)
ax[0].set_ylim(0.1, 0.42); ax[0].set_title("Rollout LPIPS (16 frames, 64 windows, lower is better)", loc="left")
ax[1].axhline(1.0, color="#8a948d", ls="--", lw=1.2); ax[1].set_ylim(0, 1.2); ax[1].set_title("Generated / real motion (val)", loc="left")
ax[2].set_yscale("log"); ax[2].set_title("Training loss (flow x-MSE)", loc="left")
for a in ax:
    a.set_xlabel("training steps (K, global batch 64)"); a.grid(color=GRID, lw=0.8); a.legend(frameon=False, fontsize=8)
fig.tight_layout()
fig.savefig("/fs/gamma-projects/audio/aryanvib/ak_runs/joint_wv17/curves.png", dpi=110)
print("ok")
