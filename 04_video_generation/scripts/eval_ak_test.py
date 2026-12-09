"""FINAL evaluation of the two Animal Kingdom big runs (FrameNet-ST vs FrameFlow-ST, scripts/train_ak.py) on ONE split.

The TEST split is scored exactly once, at the end, with the val-selected checkpoints (--split test needs
--i_am_final_test; a lock file refuses a second test scoring or a test run with different checkpoints / settings).
Smoke tests and pre-checks use --split val.

Everything that train_ak.py's validation computes is computed by train_ak.py's own code: this script imports
scripts/train_ak.py (never edits it) and reuses its window loader (AKWindows, val mode = latents + 33 real JPEG
frames), its sampler (sample_clip: framenet = one pass; flow = x-prediction, x0 = sigma * rho-correlated tangent noise
from a per-window generator seeded with crc32(video_id), --val_steps Euler steps, clamp, guidance, temp from the
checkpoint's args), its decoder call (bb.decode in chunks of 33, angle 0), HalfLPIPS.full, DinoFeats and frechet, and
- with --val_protocol 1 - runs train_ak.evaluate() itself on the same windows ("val_protocol" block: the exact
numbers the trainer's validation would print for these windows; FrameFlow sample 0 = that path's sample).

Windows: manifest_final.csv rows of the split with chunk_idx 0 and has_jump 0 (as the trainer's val), sorted by
video_id (test = 150). Methods: freeze (decoded z0 repeated), decoded truth (decoded encoder latents of frames 1..32,
the reconstruction ceiling), FrameNet (1 deterministic rollout), FrameFlow (--samples rollouts per window; sample j
seeded crc32(video_id) for j = 0 [= the trainer's val seed], crc32(f"{video_id}#{j}#{seed}") otherwise).

Metrics (horizon k = 1..32; mean over k, then over windows; 95% CI = percentile bootstrap over windows, seeded):
  decoded vs REAL frames  LPIPS, PSNR, SSIM (per k), pixel flicker mean|x_k - x_{k-1}|/2 incl. 0->1 (0..1 scale),
                          pixel-motion ratio sum_k mean|x_k - x_0|/2 over the same for the real frames,
                          FD-DINOv3 (CLS of frames 1..32 of all windows vs the real frames; each FrameFlow sample index
                          is its own set, averaged; split-half real floor), FD-dyn (DINO 4-frame feature change).
                          FrameFlow: single = mean over samples, best-of-N LPIPS (oracle per window).
  latent (SE2 sphere)     geodesic error to the encoder latent per k, predicted motion angle(z0, z^_k) vs real
                          angle(z0, z_k) (ratio of sums, and per k), latent flicker; FrameFlow: single-sample error,
                          best-of-N (sample with the lowest window-mean error), sample spread (mean pairwise angle
                          between samples, per k); latent FD proxy (token-mean trajectories, PCA-32 fit on seeded train
                          windows).
  paired                  per-window bootstrap of FrameFlow - FrameNet (and model - freeze) differences.
Outputs (--out): results_<split>.json, per_window_<split>.npz, charts/*.png, videos/*.mp4
(real | decoded truth | FrameNet | 3 FrameFlow samples, 256 px, 8 fps, labelled).

  python 04_video_generation/scripts/eval_ak_test.py --split val --max_windows 8 --fn_run R/fn --ff_run R/ff          # check / smoke
  python 04_video_generation/scripts/eval_ak_test.py --split test --i_am_final_test --fn_run R/fn --ff_run R/ff        # ONCE, at the end
"""
import argparse
import csv
import hashlib
import json
import math
import os
import os.path as osp
import sys
import time
import zlib

import numpy as np
import torch
import torch.nn.functional as Fn

VID = osp.dirname(osp.dirname(osp.abspath(__file__)))  # <repo>/04_video_generation: spherevideo/, halfsphere/, scripts/
REPO = osp.dirname(VID)  # repository root: sphere/, workspace/, _setup/ (repo-relative paths resolve here)
sys.path.insert(0, REPO)
sys.path.insert(0, VID)
sys.path.insert(0, osp.join(VID, "scripts"))
_argv = sys.argv
sys.argv = [_argv[0], "--out", "/nonexistent/eval_ak_test_unused"]  # train_ak parses its args at import time
import train_ak as TA  # noqa: E402  (read-only reuse; never edited)
sys.argv = _argv
from spherevideo.baselines import geo_deg  # noqa: E402
from spherevideo.frameflow import FrameFlow  # noqa: E402

DEFAULT_OUT = osp.join(REPO, "_setup/ucf/paper/review/ak_final")
p = argparse.ArgumentParser()
p.add_argument("--fn_run", required=True, help="FrameNet-ST run dir (train_ak.py --model framenet --out ...)")
p.add_argument("--ff_run", required=True, help="FrameFlow-ST run dir (train_ak.py --model flow --out ...)")
p.add_argument("--fn_ckpt", default="best", help="'best' = ckpt/top.json[0] (the val-selected checkpoint), 'final', or a path")
p.add_argument("--ff_ckpt", default="best")
p.add_argument("--split", required=True, choices=["val", "test"])
p.add_argument("--i_am_final_test", action="store_true", help="required for --split test (scored exactly once)")
p.add_argument("--max_windows", type=int, default=0, help="val only: evenly strided subset (train_ak --val_max rule); 0 = all")
p.add_argument("--samples", type=int, default=8, help="FrameFlow samples per window")
p.add_argument("--seed", type=int, default=0, help="all random choices derive from this (0 = sample 0 uses the trainer's val seed)")
p.add_argument("--bs", type=int, default=2, help="windows per data batch")
p.add_argument("--gen_rows", type=int, default=8, help="rows per FrameFlow sampling call (window x sample)")
p.add_argument("--workers", type=int, default=2)
p.add_argument("--val_protocol", type=int, default=1, help="also run train_ak.evaluate() on these windows for both models")
p.add_argument("--videos", type=int, default=8)
p.add_argument("--video_samples", type=int, default=3)
p.add_argument("--n_boot", type=int, default=10000)
p.add_argument("--n_boot_k", type=int, default=2000, help="bootstrap resamples for per-horizon CIs")
p.add_argument("--fd_boot", type=int, default=200, help="bootstrap resamples for FD-DINO CIs (0 = off)")
p.add_argument("--latent_fd_train", type=int, default=2048, help="train windows (seeded subset) for the latent-FD PCA; 0 = off")
p.add_argument("--out", default="", help=f"default: {DEFAULT_OUT} (test) or {DEFAULT_OUT}/smoke_val (val)")
p.add_argument("--allow_mode_mismatch", action="store_true", help="SMOKE ONLY (refused with --split test): load a checkpoint "
               "whose args.model differs from the role (e.g. a flow smoke ckpt standing in for FrameNet)")
p.add_argument("--bench_gen", type=int, default=0, help="SMOKE ONLY: also time sampling of a random-init model with the "
               "big-run architecture (width 1024, depth 8, heads 16) for runtime extrapolation")
args = p.parse_args()
T = 32
S = args.samples


# ============================================================================================================ guards
def file_digest(path, n=1 << 24):
    """sha1 of size + first and last 16 MiB (fast, identifies the checkpoint file)."""
    h = hashlib.sha1(str(osp.getsize(path)).encode())
    with open(path, "rb") as fh:
        h.update(fh.read(n))
        fh.seek(max(0, osp.getsize(path) - n))
        h.update(fh.read(n))
    return h.hexdigest()


def resolve_ckpt(run, spec):
    if spec == "best":
        top = json.load(open(osp.join(run, "ckpt", "top.json")))
        path = top[0]["path"]
    elif spec == "final":
        path = osp.join(run, "ckpt", "final.pt")
    else:
        path = spec
    for cand in (path, osp.join(REPO, path)):
        if osp.exists(cand):
            return osp.abspath(cand)
    raise SystemExit(f"checkpoint not found: {path} (run {run}, spec {spec})")


def guard(out, fn_path, ff_path):
    if args.split != "test":
        return
    if not args.i_am_final_test:
        raise SystemExit("--split test is scored exactly once, at the end: pass --i_am_final_test to confirm")
    if args.allow_mode_mismatch or args.bench_gen or args.max_windows:
        raise SystemExit("--allow_mode_mismatch / --bench_gen / --max_windows are smoke-test options, refused with --split test")
    if osp.exists(osp.join(out, "results_test.json")):
        raise SystemExit(f"{out}/results_test.json exists: the test split has already been scored (delete it by hand only if that run was invalid)")
    lock = osp.join(out, "TEST_STARTED.json")
    me = {"fn_ckpt": fn_path, "ff_ckpt": ff_path, "fn_digest": file_digest(fn_path), "ff_digest": file_digest(ff_path),
          "samples": S, "seed": args.seed}
    if osp.exists(lock):
        prev = json.load(open(lock))
        if {k: prev.get(k) for k in me} != me:
            raise SystemExit(f"{lock} records a test run with different checkpoints/settings {prev}: refusing to score test with {me}")
        print(f"WARNING: resuming an unfinished test run with identical checkpoints/settings ({lock})", flush=True)
    os.makedirs(out, exist_ok=True)
    json.dump(me | {"started": time.strftime("%F %T")}, open(lock, "w"), indent=1)


# ============================================================================================================ data
def split_rows(split, ta_args):
    """Windows of `split` exactly as train_ak.load_windows selects val (chunk_idx 0, has_jump 0, sorted by video_id).
    split == 'train': all clean train windows (any chunk)."""
    man = ta_args.manifest
    if not man:
        for name in ("manifest_final.csv", "manifest_cuts.csv", "manifest.csv"):
            if osp.exists(osp.join(ta_args.latent_dir, name)):
                man = osp.join(ta_args.latent_dir, name)
                break
    rows = list(csv.DictReader(open(man)))
    starts = {}
    for r in sorted({r["shard"] for r in rows}):
        for v in json.load(open(osp.join(ta_args.latent_dir, r, "index.json")))["videos"]:
            starts[v["video_id"]] = v["start"]
    out = []
    hj = None
    if ta_args.drop_jump and "has_jump" not in rows[0]:
        cuts = ta_args.cuts_manifest or osp.join(ta_args.latent_dir, "manifest_cuts.csv")
        hj = {(c["video_id"], int(c["chunk_idx"])): c["has_jump"] for c in csv.DictReader(open(cuts))}
    for r in rows:
        if r[ta_args.split_col].strip().lower() != split:
            continue
        r["offset"], r["chunk_idx"], r["n_frames"] = int(r["offset"]), int(r["chunk_idx"]), int(r["n_frames"])
        r["f0"] = r["offset"] - starts[r["video_id"]]
        if hj is not None:
            r["has_jump"] = hj[(r["video_id"], r["chunk_idx"])]
        if ta_args.drop_jump and str(r.get("has_jump", "0")).strip() == "1":
            continue
        if split != "train" and r["chunk_idx"] != 0:
            continue
        assert r["n_frames"] >= T + 1
        out.append(r)
    if split != "train":
        out.sort(key=lambda r: r["video_id"])
    return out, man


def ff_seed(vid, j):
    if j == 0 and args.seed == 0:
        return zlib.crc32(vid.encode())  # = train_ak.evaluate's seed for this window
    return zlib.crc32(f"{vid}#{j}#{args.seed}".encode())


# ============================================================================================================ models
def load_model(path, role, dev):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    a = dict(ck["args"])
    mode = a["model"]
    if mode != role:
        if not args.allow_mode_mismatch:
            raise SystemExit(f"{path}: args.model = {mode}, expected {role}")
        print(f"SMOKE: {path} (model={mode}) loaded as {role}", flush=True)
        mode = a["model"] = role
    ff = FrameFlow(ck["s_k"], aug_max=0.0, cond_drop=a["cond_drop"] if mode == "flow" else 0.0, tau_mode="logit",
                   noise_rho=a["noise_rho"], cons_w=0.0, mode=mode, tau_uniform_frac=a["tau_uniform_frac"], grad_ckpt=False,
                   patch=a["patch"], width=a["width"], depth=a["depth"], heads=a["heads"], dropout=0.0)
    ff.load_state_dict({k: v.float() for k, v in ck["net"].items()})
    info = {"path": path, "digest": file_digest(path), "step": ck.get("step"), "model": mode, "xpred": ck.get("xpred"),
            "params": sum(q.numel() for q in ff.net.parameters()), "val_metrics": ck.get("val_metrics"), "val_base": ck.get("base"),
            "sampling": {k: a.get(k) for k in ("sigma", "noise_rho", "clamp", "val_steps", "val_guidance", "val_temp")},
            "arch": {k: a.get(k) for k in ("patch", "width", "depth", "heads")}}
    return ff.to(dev).eval(), a, info


class Role:
    """Set train_ak's module globals (FLOW, sampling args) to this model's training settings while it samples/evaluates."""
    KEYS = ("sigma", "clamp", "val_steps", "val_guidance", "val_temp")

    def __init__(self, a):
        self.a = a

    def __enter__(self):
        self.saved = (TA.FLOW, {k: getattr(TA.args, k) for k in self.KEYS})
        TA.FLOW = self.a["model"] == "flow"
        for k in self.KEYS:
            setattr(TA.args, k, self.a[k])

    def __exit__(self, *exc):
        TA.FLOW = self.saved[0]
        for k, v in self.saved[1].items():
            setattr(TA.args, k, v)


# ============================================================================================================ metrics
def ssim(a, b):  # [F,3,H,W] in [0,1]; gaussian 11x11 sigma 1.5, mean over channels (same as scripts/i2v_metrics.py)
    g = torch.exp(-(torch.arange(11, device=a.device) - 5.0) ** 2 / (2 * 1.5 ** 2))
    w = ((g[:, None] * g[None]) / g.sum() ** 2).expand(3, 1, 11, 11)
    mu = lambda x: Fn.conv2d(x, w, groups=3)
    C1, C2 = 0.01 ** 2, 0.03 ** 2
    ma, mb = mu(a), mu(b)
    va, vb, cab = mu(a * a) - ma ** 2, mu(b * b) - mb ** 2, mu(a * b) - ma * mb
    s = ((2 * ma * mb + C1) * (2 * cab + C2)) / ((ma ** 2 + mb ** 2 + C1) * (va + vb + C2))
    return s.mean(dim=(1, 2, 3))


def pix_metrics(x, real, lp):
    """x, real [33,3,H,W] in [-1,1] (frame 0 + horizons 1..32) -> per-k lpips/psnr/ssim/move [T] + flicker scalar."""
    a, b = (x[1:] + 1) / 2, (real[1:] + 1) / 2
    mse = (a - b).square().mean(dim=(1, 2, 3))
    return {"lpips": lp.full(x[1:], real[1:]).float(), "psnr": 10 * torch.log10(1 / mse.clamp_min(1e-10)), "ssim": ssim(a, b),
            "move": (x[1:T + 1] - x[:1]).abs().mean(dim=(1, 2, 3)) / 2, "flicker": (x[1:] - x[:-1]).abs().mean() / 2}


def geo(a, b):  # [..., N, D] x2 -> [...] degrees
    sh = a.shape[:-2]
    return geo_deg(a.reshape(-1, *a.shape[-2:]), b.reshape(-1, *b.shape[-2:])).view(sh)


def lat_metrics(zh, z0, zk):
    """zh [..., T, N, D] generated, z0 [N, D], zk [T, N, D] -> err [.., T], move [.., T], flicker [.., T]."""
    z0e = z0.expand_as(zh)
    prev = torch.cat([z0e[..., :1, :, :], zh[..., :-1, :, :]], -3)
    return {"err": geo(zh, zk.expand_as(zh)), "move": geo(z0e, zh), "flicker": geo(prev, zh)}


def traj_feat(z):  # [..., T, N, D] -> [..., T*D]
    return z.float().mean(-2).flatten(-2)


class Boot:
    """Percentile bootstrap over windows with one seeded resample matrix (so every comparison is paired)."""

    def __init__(self, W, seed):
        rng = np.random.default_rng(seed)
        self.I = rng.integers(0, W, (args.n_boot, W))
        self.Ik = self.I[:args.n_boot_k]

    @staticmethod
    def ci(bs):
        lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
        return lo, hi

    def mean(self, v):  # v [W]
        lo, hi = self.ci(v[self.I].mean(1))
        return {"mean": float(v.mean()), "ci": [float(lo), float(hi)]}

    def mean_k(self, v):  # v [W, T]
        lo, hi = self.ci(v[self.Ik].mean(1))
        return {"k": r4(v.mean(0)), "k_lo": r4(lo), "k_hi": r4(hi)}

    def ratio(self, num, den):  # [W] -> ratio of sums
        lo, hi = self.ci(num[self.I].sum(1) / np.maximum(den[self.I].sum(1), 1e-12))
        return {"mean": float(num.sum() / max(den.sum(), 1e-12)), "ci": [float(lo), float(hi)]}

    def ratio_k(self, num, den):  # [W, T]
        lo, hi = self.ci(num[self.Ik].sum(1) / np.maximum(den[self.Ik].sum(1), 1e-12))
        return {"k": r4(num.sum(0) / np.maximum(den.sum(0), 1e-12)), "k_lo": r4(lo), "k_hi": r4(hi)}

    def paired(self, a, b):  # per-window a - b
        d = a - b
        bs = d[self.I].mean(1)
        lo, hi = self.ci(bs)
        return {"mean_diff": float(d.mean()), "ci": [float(lo), float(hi)], "frac_windows_a_lower": float((d < 0).mean()),
                "p_boot_two_sided": float(min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean())))}


def r4(v):
    return [round(float(x), 4) for x in np.asarray(v).reshape(-1)]


def fd_dyn(F):  # [W, T, 384] -> DINO 4-frame feature change [W*(T-4), 384]
    return (F[:, 4:] - F[:, :-4]).reshape(-1, F.shape[-1])


def fd_block(Fg, Fr, boot_idx):
    """FD-DINO (+ bootstrap CI over windows) and FD-dyn of generated features Fg [W,T,384] vs real Fr [W,T,384]."""
    r = {"fd_dino": TA.frechet(Fg.reshape(-1, Fg.shape[-1]), Fr.reshape(-1, Fr.shape[-1])), "fd_dyn": TA.frechet(fd_dyn(Fg), fd_dyn(Fr))}
    if boot_idx is not None:
        bs = [TA.frechet(Fg[i].reshape(-1, Fg.shape[-1]), Fr[i].reshape(-1, Fr.shape[-1])) for i in boot_idx]
        r["fd_dino_boot_ci"] = [float(x) for x in np.percentile(bs, [2.5, 97.5])]
    return r


# ============================================================================================================ videos
def label_strip(names, width, height=28):
    from PIL import Image, ImageDraw, ImageFont
    import matplotlib
    try:
        font = ImageFont.truetype(osp.join(matplotlib.get_data_path(), "fonts/ttf/DejaVuSans.ttf"), 15)
    except Exception:
        font = ImageFont.load_default()
    im = Image.new("RGB", (width * len(names), height), (20, 20, 20))
    d = ImageDraw.Draw(im)
    for i, n in enumerate(names):
        d.text((i * width + 8, 5), n, fill=(240, 240, 240), font=font)
    return im, font


def write_video(panels, names, path, fps=8.0):
    """panels: list of [33,3,256,256] in [-1,1] -> one labelled side-by-side mp4 (frame counter on the first label)."""
    from spherevideo.clips import write_mp4
    W = panels[0].shape[-1]
    grid = torch.cat([q.float().cpu() for q in panels], dim=-1)  # [33,3,H,W*n]
    frames = []
    for t in range(grid.shape[0]):
        im, _ = label_strip([names[0] + f"  t={t}"] + names[1:], W)
        strip = torch.from_numpy(np.asarray(im)).permute(2, 0, 1).float() / 127.5 - 1
        frames.append(torch.cat([strip, grid[t]], dim=-2))
    write_mp4(torch.stack(frames), path, fps=fps)


# ============================================================================================================ charts
COL = {"real": "#0b0b0b", "truth": "#1baf7a", "freeze": "#eda100", "framenet": "#2a78d6", "frameflow": "#eb6834",
       "frameflow_bo": "#eb6834"}


def charts(res, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(osp.join(out, "charts"), exist_ok=True)
    ks = np.arange(1, T + 1)
    D, L = res["decoded"], res["latent"]
    bo = f"best-of-{S}"

    def plot(fname, title, ylabel, series, hline=None):
        fig, ax = plt.subplots(figsize=(6.4, 3.8), dpi=150)
        for name, blk, col, ls in series:
            if blk is None:
                continue
            y = np.asarray(blk["k"])
            ax.plot(ks, y, color=col, lw=2, ls=ls, label=name)
            if "k_lo" in blk:
                ax.fill_between(ks, blk["k_lo"], blk["k_hi"], color=col, alpha=0.10, lw=0)
        if hline is not None:
            ax.axhline(hline, color="#888888", lw=1, ls=":")
        ax.set_xlabel("horizon k (frames at 8 fps)")
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=11, loc="left")
        ax.grid(alpha=0.25, lw=0.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.set_xlim(1, T)
        ax.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        fig.savefig(osp.join(out, "charts", fname))
        plt.close(fig)
        return f"charts/{fname}"

    files = {}
    for m, lab, hl in (("lpips", "LPIPS vs real (lower is better)", None), ("psnr", "PSNR vs real, dB (higher is better)", None),
                       ("ssim", "SSIM vs real (higher is better)", None)):
        files[m] = plot(f"{m}_k.png", f"Decoded {lab}", m.upper(), [
            ("decoded truth", D["truth"][f"{m}_k"], COL["truth"], "--"), ("freeze", D["freeze"][f"{m}_k"], COL["freeze"], ":"),
            ("FrameNet", D["framenet"][f"{m}_k"], COL["framenet"], "-"), (f"FrameFlow (single, mean of {S})", D["frameflow"][f"{m}_k"], COL["frameflow"], "-")])
    files["geo_err"] = plot("geo_err_k.png", "Latent geodesic error to the encoder latent (deg)", "degrees", [
        ("freeze (= real motion)", L["freeze"]["err_k"], COL["freeze"], ":"), ("FrameNet", L["framenet"]["err_k"], COL["framenet"], "-"),
        ("FrameFlow single", L["frameflow"]["err_k"], COL["frameflow"], "-"), (f"FrameFlow {bo}", L["frameflow"]["err_bo_k"], COL["frameflow_bo"], "--")])
    files["motion"] = plot("motion_k.png", "Latent motion: angle(z0, z_k) (deg)", "degrees", [
        ("real", L["real"]["move_k"], COL["real"], "-"), ("FrameNet", L["framenet"]["move_k"], COL["framenet"], "-"),
        ("FrameFlow", L["frameflow"]["move_k"], COL["frameflow"], "-")])
    files["motion_ratio"] = plot("motion_ratio_k.png", "Latent motion ratio predicted / real (band = +-20%)", "ratio", [
        ("FrameNet", L["framenet"]["move_ratio_k"], COL["framenet"], "-"), ("FrameFlow", L["frameflow"]["move_ratio_k"], COL["frameflow"], "-")], hline=1.0)
    files["pix_motion"] = plot("pix_motion_k.png", "Pixel motion mean|x_k - x_0| (0..1)", "mean abs diff", [
        ("real", D["real"]["move_k"], COL["real"], "-"), ("decoded truth", D["truth"]["move_k"], COL["truth"], "--"),
        ("FrameNet", D["framenet"]["move_k"], COL["framenet"], "-"), ("FrameFlow", D["frameflow"]["move_k"], COL["frameflow"], "-")])
    files["spread"] = plot("ff_spread_k.png", f"FrameFlow sample spread: mean pairwise angle of {S} samples (deg)", "degrees", [
        ("FrameFlow spread", L["frameflow"]["spread_k"], COL["frameflow"], "-"), ("FrameFlow single error", L["frameflow"]["err_k"], "#888888", ":")])
    return files


# ============================================================================================================ main
@torch.no_grad()
def main():
    t_start = time.time()
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True  # as train_ak.main (validation runs under these settings)
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = False
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    out = args.out or (DEFAULT_OUT if args.split == "test" else osp.join(DEFAULT_OUT, "smoke_val"))
    fn_path, ff_path = resolve_ckpt(args.fn_run, args.fn_ckpt), resolve_ckpt(args.ff_run, args.ff_ckpt)
    guard(out, fn_path, ff_path)
    os.makedirs(out, exist_ok=True)
    tm = {}

    def tick(k, t0):
        torch.cuda.synchronize()
        tm[k] = tm.get(k, 0.0) + time.time() - t0

    fn, fa, fn_info = load_model(fn_path, "framenet", dev)
    ff, aa, ff_info = load_model(ff_path, "flow", dev)
    for k in ("latent_dir", "frames_dir", "videos_dir", "T", "drop_jump", "split_col", "dec_job", "dec_ckpt", "dec_dev_dir"):
        if fa.get(k) != aa.get(k):
            raise SystemExit(f"the two runs disagree on {k}: {fa.get(k)} vs {aa.get(k)}")
    assert aa["T"] == T
    if not torch.allclose(fn.s_k.cpu(), ff.s_k.cpu(), atol=1e-5):
        print(f"WARNING: s_k differs between runs (max |diff| {float((fn.s_k - ff.s_k).abs().max()):.2e} rad)", flush=True)
    # trainer's data / validation settings (from the FrameFlow run; identical in both)
    for k in ("latent_dir", "manifest", "frames_dir", "videos_dir", "split_col", "drop_jump", "cuts_manifest", "dec_job", "dec_ckpt", "dec_dev_dir", "val_bs"):
        setattr(TA.args, k, aa.get(k, getattr(TA.args, k)))
    TA.args.temp_split, TA.args.val_max, TA.args.T, TA.args.workers = 0, 0, T, args.workers

    rows, man = split_rows(args.split, TA.args)
    if args.split == "val":
        _, ta_val, _ = TA.load_windows()  # trainer's own val selection (val_max 0): must be the same window list
        assert [(r["video_id"], r["chunk_idx"]) for r in rows] == [(r["video_id"], r["chunk_idx"]) for r in ta_val], "val selection differs from train_ak"
        if args.max_windows:
            rows = rows[::max(1, len(rows) // args.max_windows)][:args.max_windows]  # = train_ak --val_max rule
    W = len(rows)
    print(f"{args.split}: {W} windows from {man}; FrameNet {fn_path} (step {fn_info['step']}), FrameFlow {ff_path} (step {ff_info['step']}); "
          f"{S} samples; out {out}", flush=True)
    vids = [r["video_id"] for r in rows]

    # frozen decoder + LPIPS + DINO: exactly as train_ak.main
    from halfsphere.backbone import SE2Backbone
    from halfsphere.metrics import HalfLPIPS
    bb = SE2Backbone.from_checkpoint(aa["dec_job"], ckpt_fname=aa["dec_ckpt"], dev_dir=aa["dec_dev_dir"], device=dev,
                                     compute_dtype=torch.bfloat16 if aa.get("pix_bf16", 1) else torch.float32)
    bb.g.requires_grad_(False)
    assert aa.get("dec_attn", "native") == "native", "manual decoder attention not supported here"
    bb.g.encoder = None
    lp = HalfLPIPS(dev)
    lp.fn.requires_grad_(False)
    dino = TA.DinoFeats(dev)
    dec = lambda z: torch.cat([bb.decode(z[i:i + 33], 0.0) for i in range(0, z.shape[0], 33)]).float().clamp(-1, 1)  # = train_ak.evaluate

    res = {"split": args.split, "windows": W, "video_ids": vids, "manifest": man, "samples": S, "seed": args.seed,
           "seeds": {"framenet": "deterministic", "frameflow": "sample 0: crc32(video_id) (= train_ak val); j>0: crc32(f'{video_id}#{j}#{seed}')",
                     "bootstrap": args.seed + 12345, "videos": args.seed + 7, "latent_fd_train": 12345 + args.seed},
           "models": {"framenet": fn_info, "frameflow": ff_info}, "decoder": f"{aa['dec_job']}/{aa['dec_ckpt']}",
           "smoke": bool(args.allow_mode_mismatch or args.bench_gen or args.split != "test"),
           "run_top": {k: (json.load(open(osp.join(r, "ckpt", "top.json"))) if osp.exists(osp.join(r, "ckpt", "top.json")) else None)
                       for k, r in (("framenet", args.fn_run), ("frameflow", args.ff_run))},
           "window_fp": hashlib.md5(json.dumps([(r["video_id"], r["chunk_idx"]) for r in rows]).encode()).hexdigest()}

    # ---------------- latent-FD PCA, fit on seeded train windows (real encoder latents)
    pca = None
    if args.latent_fd_train:
        t0 = time.time()
        tr, _ = split_rows("train", TA.args)
        g = torch.Generator().manual_seed(12345 + args.seed)
        sub = torch.randperm(len(tr), generator=g)[:args.latent_fd_train].tolist()
        dl = TA.loader(TA.AKWindows(tr, "latents", T), TA.ListSampler(sub), 32, args.workers)
        Fx = torch.cat([traj_feat(z[:, 1:].to(dev).float()).cpu() for z, _ in dl]).double()
        mu = Fx.mean(0)
        _, _, Vh = torch.linalg.svd(Fx - mu, full_matrices=False)  # exact (deterministic) PCA
        V = Vh[:32].T
        pca = lambda x: ((x.double().cpu() - mu) @ V).numpy()
        res["latent_fd_pca"] = {"train_windows": len(sub), "dims": 32}
        tick("latent_fd_pca", t0)

    # ---------------- main pass
    rng = np.random.default_rng(args.seed + 7)
    vid_set = set(sorted(rng.choice(W, min(args.videos, W), replace=False).tolist())) if args.videos else set()
    P = {m: {k: [] for k in ("lpips", "psnr", "ssim", "move", "flicker")} for m in ("truth", "freeze", "framenet", "frameflow")}
    P["real"] = {"move": [], "flicker": []}
    Lt = {m: {k: [] for k in ("err", "move", "flicker")} for m in ("freeze", "framenet", "frameflow")}
    Lt["real"] = {"move": [], "flicker": []}
    Lt["frameflow"]["spread"] = []
    Fd = {m: [] for m in ("real", "truth", "freeze", "framenet", "frameflow")}
    Tr = {m: [] for m in ("real", "freeze", "framenet", "frameflow")}
    videos = []
    dl = TA.loader(TA.AKWindows(rows, "val", T), TA.ListSampler(list(range(W))), args.bs, args.workers)
    pairs = [(i, j) for i in range(S) for j in range(i + 1, S)]
    for z, fr, ii in dl:
        z = z.to(dev).float()
        real = fr.to(dev).float() / 127.5 - 1  # [B,33,3,H,W]
        z0, zk = z[:, 0], z[:, 1:]
        B = z.shape[0]
        wv = [vids[int(i)] for i in ii]
        t0 = time.time()
        with Role(fa):
            zfn = TA.sample_clip(fn, z0, [ff_seed(v, 0) for v in wv], T)
        tick("gen_framenet", t0)
        t0 = time.time()
        rep = z0.repeat_interleave(S, 0)
        seeds = [ff_seed(v, j) for v in wv for j in range(S)]
        with Role(aa):
            zff = torch.cat([TA.sample_clip(ff, rep[i:i + args.gen_rows], seeds[i:i + args.gen_rows], T)
                             for i in range(0, rep.shape[0], args.gen_rows)]).view(B, S, T, *z0.shape[1:])
        tick("gen_frameflow", t0)
        t0 = time.time()
        for b in range(B):
            # latent
            mf, mff = lat_metrics(zfn[b], z0[b], zk[b]), lat_metrics(zff[b], z0[b], zk[b])
            rm = lat_metrics(zk[b], z0[b], zk[b])
            for k in ("err", "move", "flicker"):
                Lt["framenet"][k].append(mf[k].cpu().numpy())
                Lt["frameflow"][k].append(mff[k].cpu().numpy())  # [S,T]
            Lt["freeze"]["err"].append(rm["move"].cpu().numpy())
            Lt["freeze"]["move"].append(np.zeros(T))
            Lt["freeze"]["flicker"].append(np.zeros(T))
            Lt["real"]["move"].append(rm["move"].cpu().numpy())
            Lt["real"]["flicker"].append(rm["flicker"].cpu().numpy())
            Lt["frameflow"]["spread"].append(torch.stack([geo(zff[b, i], zff[b, j]) for i, j in pairs]).mean(0).cpu().numpy()
                                             if pairs else np.zeros(T))
            Tr["real"].append(traj_feat(zk[b]).cpu())
            Tr["freeze"].append(traj_feat(z0[b].expand(T, *z0.shape[1:])).cpu())
            Tr["framenet"].append(traj_feat(zfn[b]).cpu())
            Tr["frameflow"].append(traj_feat(zff[b]).cpu())  # [S, T*D]
            # decoded
            xr = real[b]
            xt = dec(z[b])
            xfn = dec(torch.cat([z0[b:b + 1], zfn[b]]))
            xff = [dec(torch.cat([z0[b:b + 1], zff[b, j]])) for j in range(S)]
            xfz = xfn[:1].expand(T + 1, -1, -1, -1)  # freeze = decoded z0 (as train_ak: frame 0 of the generated path)
            P["real"]["move"].append(((xr[1:T + 1] - xr[:1]).abs().mean(dim=(1, 2, 3)) / 2).cpu().numpy())
            P["real"]["flicker"].append(float((xr[1:] - xr[:-1]).abs().mean() / 2))
            for m, x in (("truth", xt), ("freeze", xfz), ("framenet", xfn)):
                pm = pix_metrics(x, xr, lp)
                for k, v in pm.items():
                    P[m][k].append(v.cpu().numpy())
            pms = [pix_metrics(x, xr, lp) for x in xff]
            for k in P["frameflow"]:
                P["frameflow"][k].append(np.stack([q[k].cpu().numpy() for q in pms]))  # [S,T] / [S]
            Fd["real"].append(dino(xr[1:]).numpy())
            Fd["truth"].append(dino(xt[1:]).numpy())
            Fd["freeze"].append(dino(xfz[:1]).expand(T, -1).numpy())
            Fd["framenet"].append(dino(xfn[1:]).numpy())
            Fd["frameflow"].append(np.stack([dino(x[1:]).numpy() for x in xff]))  # [S,T,384]
            wi = int(ii[b])
            if wi in vid_set:
                names = ["real", "decoded truth", "FrameNet"] + [f"FrameFlow s{j + 1}" for j in range(min(args.video_samples, S))]
                fname = f"{args.split}_{wi:03d}_{wv[b]}.mp4"
                write_video([xr, xt, xfn] + xff[:args.video_samples], names, osp.join(out, "videos", fname))
                videos.append({"file": f"videos/{fname}", "window": wi, "video_id": wv[b], "panels": names,
                               "lpips": {"framenet": float(P["framenet"]["lpips"][-1].mean()),
                                         **{f"frameflow_s{j + 1}": float(pms[j]["lpips"].mean()) for j in range(min(args.video_samples, S))}}})
        tick("decode_metrics", t0)
        print(f"  {len(Lt['real']['move'])}/{W} windows  {time.time() - t_start:.0f} s", flush=True)

    # ---------------- aggregate
    t0 = time.time()
    bt = Boot(W, args.seed + 12345)
    A = lambda L: np.stack(L).astype(np.float64)
    D = {"real": {"pix_flicker": bt.mean(A(P["real"]["flicker"])), "move_k": bt.mean_k(A(P["real"]["move"]))}}
    rmv = A(P["real"]["move"])  # [W,T]
    per_window = {"video_id": vids}
    for m in ("truth", "freeze", "framenet", "frameflow"):
        q = {k: A(v) for k, v in P[m].items()}
        if m == "frameflow":  # single = mean over samples
            qs = {k: v.mean(1) for k, v in q.items()}
        else:
            qs = q
        blk = {}
        for k in ("lpips", "psnr", "ssim"):
            blk[k] = bt.mean(qs[k].mean(1))
            blk[f"{k}_k"] = bt.mean_k(qs[k])
            per_window[f"{m}_{k}"] = r4(qs[k].mean(1))
        blk["pix_flicker"] = bt.mean(qs["flicker"])
        blk["pix_move_ratio"] = bt.ratio(qs["move"].sum(1), rmv.sum(1))
        blk["pix_move_ratio_k"] = bt.ratio_k(qs["move"], rmv)
        blk["move_k"] = bt.mean_k(qs["move"])
        if m == "frameflow":
            lw = q["lpips"].mean(2)  # [W,S]
            blk["lpips_best"] = bt.mean(lw.min(1))
            blk["lpips_s0"] = bt.mean(lw[:, 0])
            blk["pix_flicker_s0"] = bt.mean(q["flicker"][:, 0])
            blk["pix_move_ratio_s0"] = bt.ratio(q["move"][:, 0].sum(1), rmv.sum(1))
            blk["lpips_per_sample"] = r4(lw.mean(0))
            per_window["frameflow_lpips_best"] = r4(lw.min(1))
        D[m] = blk
    # FD-DINO / FD-dyn vs the real frames of these windows
    Fr = np.stack(Fd["real"])  # [W,T,384]
    fdr = np.random.default_rng(args.seed + 12345)
    fidx = [fdr.integers(0, W, W) for _ in range(args.fd_boot)] if args.fd_boot else None
    for m in ("truth", "freeze", "framenet"):
        D[m].update(fd_block(np.stack(Fd[m]), Fr, fidx))
    Fg = np.stack(Fd["frameflow"])  # [W,S,T,384]
    sets = [fd_block(Fg[:, j], Fr, fidx if j == 0 else None) for j in range(S)]
    D["frameflow"].update({"fd_dino": float(np.mean([s["fd_dino"] for s in sets])), "fd_dyn": float(np.mean([s["fd_dyn"] for s in sets])),
                           "fd_dino_s0": sets[0]["fd_dino"], "fd_dino_s0_boot_ci": sets[0].get("fd_dino_boot_ci"),
                           "fd_dino_sets": [round(s["fd_dino"], 3) for s in sets]})
    h = Fr[0::2].reshape(-1, 384), Fr[1::2].reshape(-1, 384)
    D["real_halves"] = {"fd_dino": TA.frechet(*h), "fd_dyn": TA.frechet(fd_dyn(Fr[0::2]), fd_dyn(Fr[1::2]))}
    D["frames_per_set"] = int(Fr.shape[0] * Fr.shape[1])
    res["decoded"] = D
    # latent
    Lr = {"move_k": bt.mean_k(A(Lt["real"]["move"])), "flicker_k": bt.mean_k(A(Lt["real"]["flicker"])),
          "move": bt.mean(A(Lt["real"]["move"]).mean(1)), "flicker": bt.mean(A(Lt["real"]["flicker"]).mean(1))}
    rmo = A(Lt["real"]["move"])
    Lres = {"real": Lr}
    for m in ("freeze", "framenet", "frameflow"):
        q = {k: A(v) for k, v in Lt[m].items()}
        qs = {k: (v.mean(1) if m == "frameflow" and v.ndim == 3 else v) for k, v in q.items()}
        blk = {"err": bt.mean(qs["err"].mean(1)), "err_k": bt.mean_k(qs["err"]), "move_k": bt.mean_k(qs["move"]),
               "move_ratio": bt.ratio(qs["move"].sum(1), rmo.sum(1)), "move_ratio_k": bt.ratio_k(qs["move"], rmo),
               "flicker": bt.mean(qs["flicker"].mean(1)), "flicker_k": bt.mean_k(qs["flicker"])}
        mk = np.asarray(blk["move_ratio_k"]["k"])
        blk["move_ratio_k_min"], blk["move_ratio_k_max"] = float(mk.min()), float(mk.max())
        blk["move_ratio_k_frac_within_20pct"] = float((np.abs(mk - 1) <= 0.2).mean())
        per_window[f"{m}_geo_err"] = r4(qs["err"].mean(1))
        if m == "frameflow":
            E = q["err"]  # [W,S,T]
            best = E[np.arange(W), E.mean(2).argmin(1)]  # [W,T]
            blk.update({"err_bo": bt.mean(best.mean(1)), "err_bo_k": bt.mean_k(best), "err_s0": bt.mean(E[:, 0].mean(1)),
                        "spread": bt.mean(q["spread"].mean(1)), "spread_k": bt.mean_k(q["spread"]),
                        "err_per_sample": r4(E.mean((0, 2)))})
            per_window["frameflow_geo_err_bo"] = r4(best.mean(1))
            lat_best_idx = E.mean(2).argmin(1)
            D["frameflow"]["lpips_at_latent_best"] = bt.mean(A(P["frameflow"]["lpips"]).mean(2)[np.arange(W), lat_best_idx])
        Lres[m] = blk
    if pca is not None:
        fr_ = pca(torch.stack(Tr["real"]))
        fdl = {m: TA.frechet(pca(torch.stack(Tr[m])), fr_) for m in ("freeze", "framenet")}
        ffs = torch.stack(Tr["frameflow"])  # [W,S,T*D]
        fdl["frameflow"] = float(np.mean([TA.frechet(pca(ffs[:, j]), fr_) for j in range(S)]))
        fdl["real_halves"] = TA.frechet(fr_[0::2], fr_[1::2])
        Lres["fd_proxy"] = fdl
    res["latent"] = Lres
    # paired differences (per window)
    pw = lambda k: np.asarray(per_window[k], dtype=np.float64)
    res["paired"] = {
        "geo_err: frameflow_single - framenet": bt.paired(pw("frameflow_geo_err"), pw("framenet_geo_err")),
        f"geo_err: frameflow_bo{S} - framenet": bt.paired(pw("frameflow_geo_err_bo"), pw("framenet_geo_err")),
        "lpips: frameflow_single - framenet": bt.paired(pw("frameflow_lpips"), pw("framenet_lpips")),
        f"lpips: frameflow_bo{S} - framenet": bt.paired(pw("frameflow_lpips_best"), pw("framenet_lpips")),
        "psnr: frameflow_single - framenet": bt.paired(pw("frameflow_psnr"), pw("framenet_psnr")),
        "ssim: frameflow_single - framenet": bt.paired(pw("frameflow_ssim"), pw("framenet_ssim")),
        "pix_flicker: frameflow_single - framenet": bt.paired(A(P["frameflow"]["flicker"]).mean(1), A(P["framenet"]["flicker"])),
        "lpips: framenet - freeze": bt.paired(pw("framenet_lpips"), pw("freeze_lpips")),
        "lpips: frameflow_single - freeze": bt.paired(pw("frameflow_lpips"), pw("freeze_lpips")),
        "geo_err: framenet - freeze": bt.paired(pw("framenet_geo_err"), pw("freeze_geo_err")),
        "geo_err: frameflow_single - freeze": bt.paired(pw("frameflow_geo_err"), pw("freeze_geo_err")),
        "pix_flicker: framenet - truth": bt.paired(A(P["framenet"]["flicker"]), A(P["truth"]["flicker"])),
        "pix_flicker: frameflow_single - truth": bt.paired(A(P["frameflow"]["flicker"]).mean(1), A(P["truth"]["flicker"])),
    }
    res["per_window"] = per_window
    res["videos"] = videos
    tick("aggregate", t0)
    np.savez_compressed(osp.join(out, f"per_window_{args.split}.npz"), video_ids=np.array(vids),
                        **{f"pix_{m}_{k}": A(v) for m in P for k, v in P[m].items()},
                        **{f"lat_{m}_{k}": A(v) for m in Lt for k, v in Lt[m].items()})

    # ---------------- the trainer's own validation function on these windows (exact val protocol numbers)
    if args.val_protocol:
        t0 = time.time()
        vp = {}
        for name, model, a in (("framenet", fn, fa), ("frameflow", ff, aa)):
            with Role(a):
                vp[name] = TA.evaluate(model, rows, bb, lp, dino, T, 0, 1, dev, need_base=True)
            model.eval()
        vp["consistency"] = {"framenet_lpips_diff": vp["framenet"]["lpips"] - D["framenet"]["lpips"]["mean"],
                             "frameflow_s0_lpips_diff": vp["frameflow"]["lpips"] - D["frameflow"]["lpips_s0"]["mean"],
                             "freeze_lpips_diff": vp["framenet"]["freeze_lpips"] - D["freeze"]["lpips"]["mean"],
                             "truth_lpips_diff": vp["framenet"]["truth_lpips"] - D["truth"]["lpips"]["mean"]}
        res["val_protocol"] = vp
        tick("val_protocol", t0)

    # ---------------- runtime benchmark of the big-run architecture (smoke only)
    if args.bench_gen:
        t0 = time.time()
        big = FrameFlow(ff.s_k.cpu(), noise_rho=aa["noise_rho"], mode="flow", patch=1, width=1024, depth=8, heads=16, dropout=0.0).to(dev).eval()
        rep = z0[:1].repeat(args.gen_rows, 1, 1)
        with Role(aa | {"val_steps": 25}):
            TA.sample_clip(big, rep, list(range(args.gen_rows)), T)  # warm-up
            torch.cuda.synchronize()
            t1 = time.time()
            TA.sample_clip(big, rep, list(range(args.gen_rows)), T)
            torch.cuda.synchronize()
            t_ff = time.time() - t1
        big.mode = "framenet"
        with Role(fa | {"model": "framenet"}):
            torch.cuda.synchronize()
            t1 = time.time()
            TA.sample_clip(big, z0[:1].repeat(args.bs, 1, 1), [0] * args.bs, T)
            torch.cuda.synchronize()
            t_fn = time.time() - t1
        res["bench_big_arch"] = {"params": sum(q.numel() for q in big.net.parameters()), "frameflow_s_per_window": t_ff * S / args.gen_rows,
                                 "framenet_s_per_window": t_fn / args.bs, "frameflow_rows": args.gen_rows, "steps": 25}
        del big
        tick("bench", t0)

    res["charts"] = charts(res, out)
    res["timing_s"] = {k: round(v, 1) for k, v in tm.items()} | {"total": round(time.time() - t_start, 1)}
    path = osp.join(out, f"results_{args.split}.json")
    json.dump(res, open(path + ".tmp", "w"), indent=1)
    os.replace(path + ".tmp", path)
    # summary
    print(f"\n== {args.split} ({W} windows) ==", flush=True)
    for m in ("truth", "freeze", "framenet", "frameflow"):
        d = D[m]
        print(f"{m:10s} LPIPS {d['lpips']['mean']:.4f} [{d['lpips']['ci'][0]:.4f},{d['lpips']['ci'][1]:.4f}] PSNR {d['psnr']['mean']:.2f} "
              f"SSIM {d['ssim']['mean']:.4f} flicker {d['pix_flicker']['mean']:.4f} pix-motion {d['pix_move_ratio']['mean']:.3f} FD-DINO {d['fd_dino']:.2f}", flush=True)
    print(f"real       flicker {D['real']['pix_flicker']['mean']:.4f}; FD-DINO real halves {D['real_halves']['fd_dino']:.2f}", flush=True)
    for m in ("freeze", "framenet", "frameflow"):
        l_ = Lres[m]
        extra = f" bo{S} {l_['err_bo']['mean']:.3f} spread {l_['spread']['mean']:.3f}" if m == "frameflow" else ""
        print(f"latent {m:10s} err {l_['err']['mean']:.3f}{extra} motion ratio {l_['move_ratio']['mean']:.3f} "
              f"(k {l_['move_ratio_k_min']:.2f}-{l_['move_ratio_k_max']:.2f})", flush=True)
    for k, v in res["paired"].items():
        print(f"paired {k:42s} {v['mean_diff']:+.4f} [{v['ci'][0]:+.4f},{v['ci'][1]:+.4f}]", flush=True)
    if "val_protocol" in res:
        print(f"val_protocol consistency {json.dumps(res['val_protocol']['consistency'])}", flush=True)
    print(f"timing {json.dumps(res['timing_s'])}\nwrote {path}", flush=True)
    os._exit(0)  # DataLoader workers


if __name__ == "__main__":
    main()
