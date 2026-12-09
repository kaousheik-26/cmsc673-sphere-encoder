"""FrameFlow-PF showcase strips (display only): several fixed-seed samples per window, layout as render_ak_pf_showcase.py.

Windows (fixed before any results), as render_ak_pf_showcase.py:
  train / test  the 10 showcase windows of --showcase (5 train + 5 test; skipped with a warning if the file is missing);
  val           --n_val val windows, random.Random(0).sample(rows of the manifest with split == 'val', n_val).
Test windows are display only (never used for training or checkpoint selection).

Model: a FrameFlow-PF checkpoint (<run>/ckpt/best.pt | latest.pt | a path; fp16 EMA net + the jointly fine-tuned
decoder). Sampling: FrameFlowPF.sample on all k = 1..32 of a window as one batch, Heun / CFG settings from the
checkpoint's "sampler" entry unless overridden (--steps / --guidance / --grid_power / --sampler); sample s of window b
of split i uses the fixed seed ((seed * 1009 + s) * 1000003 + 100 i + b), so renders are reproducible and comparable
across checkpoints. Decoding: the checkpoint's decoder (attention kernel = the run's --dec_sdpa).

Outputs (--out_root, default _setup/ucf/page/videos_ak/ff_pf_show):
  <label>_step<NNNNN>_<split>_s<j>.mp4   sample j (j < --n_samples): 5 windows side by side, 1280x256, 33 frames, 8 fps;
                                         frame 0 = the REAL frame 0, frames 1..32 = decoded samples
  <label>_step<NNNNN>_<split>_grid.mp4   all samples stacked (rows = samples, columns = windows)
  truth_<label>_step<NNNNN>_<split>.mp4  (--truth 1) decoded encoder latents with the same decoder
  real_<split>.mp4                       once: the real frames
  ff_pf.json                             per (label, step, split): per-sample lpips / motion / geodesic error, per-window
                                         diversity (mean pairwise geodesic angle between the samples, deg), best-of-n error

  python 04_video_generation/scripts/render_ak_pf_flow.py --run runs/frameflow_pf_h100 --ckpt best --label best
"""
import argparse
import csv
import fcntl
import gc
import io
import itertools
import json
import os
import os.path as osp
import random
import subprocess
import sys
import time

import numpy as np
import torch

VID = osp.dirname(osp.dirname(osp.abspath(__file__)))  # <repo>/04_video_generation: spherevideo/, halfsphere/, scripts/
REPO = osp.dirname(VID)  # repository root: sphere/, workspace/, _setup/ (repo-relative paths resolve here)
sys.path.insert(0, REPO)
sys.path.insert(0, VID)
sys.path.insert(0, osp.join(VID, "scripts"))
from ak_frames import load_window  # noqa: E402
from spherevideo.baselines import geo_deg  # noqa: E402
from spherevideo.frameflow_pf import FrameFlowPF  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--run", required=True)
p.add_argument("--ckpt", default="best", help="'best' / 'latest' (= <run>/ckpt/<x>.pt) or a path")
p.add_argument("--label", default="", help="file label (default: the --ckpt spec, or 'ckpt' for a path)")
p.add_argument("--showcase", default=osp.join(REPO, "_setup/ucf/paper/review/ak_showcase/showcase.json"))
p.add_argument("--n_val", type=int, default=5)
p.add_argument("--n_samples", type=int, default=3)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--steps", type=int, default=0, help="0 = the checkpoint's sampler setting")
p.add_argument("--guidance", type=float, default=-1, help="< 0 = the checkpoint's sampler setting")
p.add_argument("--grid_power", type=float, default=-1, help="< 0 = the checkpoint's sampler setting")
p.add_argument("--sampler", default="", choices=["", "heun", "euler"], help="'' = the checkpoint's sampler setting")
p.add_argument("--out_root", default=osp.join(REPO, "_setup/ucf/page/videos_ak/ff_pf_show"))
p.add_argument("--truth", type=int, default=1, help="also write the decoded-truth strips (this checkpoint's decoder)")
p.add_argument("--force", type=int, default=0, help="re-render even if (label, step) is already in ff_pf.json")
p.add_argument("--retries", type=int, default=30)
a = p.parse_args()
a.run, a.showcase, a.out_root = osp.abspath(a.run), osp.abspath(a.showcase), osp.abspath(a.out_root)
if a.ckpt not in ("best", "latest"):
    a.ckpt = osp.abspath(a.ckpt)
os.chdir(REPO)  # decoder / LPIPS paths are relative to the repo (relative CLI paths above are taken from the caller's cwd)
T = 32
t_start = time.time()
dev = torch.device("cuda")
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
label = a.label or (a.ckpt if a.ckpt in ("best", "latest") else "ckpt")


def log(msg):
    print(f"{time.strftime('%F %T')} [ffpf-render] {msg}", flush=True)


# ------------------------------------------------------------------------------------------------ checkpoint (retry)
def read_ckpt(path):
    last = None
    for i in range(a.retries):
        try:
            st = os.stat(path)
            with open(path, "rb") as fh:
                buf = fh.read()
            if len(buf) != st.st_size:
                raise IOError(f"short read {len(buf)} / {st.st_size}")
            ck = torch.load(io.BytesIO(buf), map_location="cpu", weights_only=False)
            del buf
            return ck
        except Exception as ex:  # noqa: BLE001
            last = ex
            log(f"read failed ({ex!r}); retry {i + 1}/{a.retries} in 20 s")
            gc.collect()
            time.sleep(20)
    raise SystemExit(f"could not read {path}: {last!r}")


ck_path = osp.join(a.run, "ckpt", f"{a.ckpt}.pt") if a.ckpt in ("best", "latest") else a.ckpt
t0 = time.time()
ck = read_ckpt(ck_path)
assert ck.get("model") == "frameflow_pf", (ck_path, ck.get("model"))
step, rargs = int(ck["step"]), dict(ck["args"])
sk = dict(ck.get("sampler") or {"steps": 50, "guidance": 1.5, "grid_power": 2.0, "method": "heun"})
if a.steps > 0:
    sk["steps"] = a.steps
if a.guidance >= 0:
    sk["guidance"] = a.guidance
if a.grid_power >= 0:
    sk["grid_power"] = a.grid_power
if a.sampler:
    sk["method"] = a.sampler
sigma = float(rargs.get("sigma", 1.0))
log(f"{ck_path}: step {step} loaded in {time.time() - t0:.0f} s; sampler {sk}, sigma {sigma}")

OUT = a.out_root
os.makedirs(OUT, exist_ok=True)
PJ = osp.join(OUT, "ff_pf.json")
LOCK = osp.join(OUT, ".ff_pf.lock")
read_pj = lambda: json.load(open(PJ)) if osp.exists(PJ) else {}
if not a.force and any(r["label"] == label and r["step"] == step for r in read_pj().get("renders", [])):
    log(f"{label} step {step} already rendered: skip (--force 1 to redo)")
    sys.exit(0)

# ------------------------------------------------------------------------------------------------ windows (CPU)
LAT = rargs["latent_dir"]
FR = rargs["frames_dir"]
splits = {}
if osp.exists(a.showcase):
    SC = json.load(open(a.showcase))
    splits = {s: [dict(w, offset=int(w["offset"]), first_frame=int(w["first_frame"])) for w in SC if w["split"] == s] for s in ("train", "test")}
else:
    log(f"{a.showcase} missing: val windows only")
man = rargs.get("manifest") or osp.join(LAT, "manifest_final.csv")
rows = list(csv.DictReader(open(man)))
starts = {}
for sh in sorted({r["shard"] for r in rows}):
    for v in json.load(open(osp.join(LAT, sh, "index.json")))["videos"]:
        starts[v["video_id"]] = v["start"]
val = random.Random(0).sample([r for r in rows if r["split"] == "val"], a.n_val)
splits["val"] = [{"id": f"va{j + 1:02d}", "video_id": r["video_id"], "chunk_idx": r["chunk_idx"], "shard": r["shard"],
                  "offset": int(r["offset"]), "first_frame": int(r["offset"]) - starts[r["video_id"]], "split": "val",
                  "has_jump": r.get("has_jump"), "desc": f"val {r['video_id']} window {r['chunk_idx']}"} for j, r in enumerate(val)]
splits = {s: ws for s, ws in splits.items() if ws}
mm = {}


def latents(w):
    if w["shard"] not in mm:
        path = osp.join(LAT, w["shard"], "latents.f16")
        mm[w["shard"]] = np.memmap(path, dtype=np.float16, mode="r", shape=(osp.getsize(path) // (256 * 384 * 2), 256, 384))
    o = w["offset"]
    return torch.from_numpy(np.array(mm[w["shard"]][o:o + T + 1])).float()  # [33,256,384]


Z = {s: torch.stack([latents(w) for w in ws]) for s, ws in splits.items()}  # [n,33,N,D]
R = {s: torch.stack([load_window(w["video_id"], w["first_frame"], range(T + 1), root=FR) for w in ws]) for s, ws in splits.items()}

# ------------------------------------------------------------------------------------------------ model + decoder
net = FrameFlowPF(ck["s_k"], width=rargs["width"], depth=rargs["depth"], heads=rargs["heads"], head_init=rargs["head_init"])
net.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in ck["net"].items()})
net = net.to(dev).eval().requires_grad_(False)
from halfsphere.backbone import SE2Backbone  # noqa: E402
from halfsphere.metrics import HalfLPIPS  # noqa: E402

bb = SE2Backbone.from_checkpoint(rargs["dec_job"], ckpt_fname=rargs["dec_ckpt"], dev_dir=rargs["dec_dev_dir"], device=dev,
                                 compute_dtype=torch.bfloat16)
bb.g.encoder = None
bb.g.decoder.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in ck["dec"].items()}, strict=True)
sd_mode = rargs.get("dec_sdpa", "keep")
if sd_mode != "keep":
    for m in bb.g.decoder.modules():
        if hasattr(m, "sdpa_mode"):
            m.sdpa_mode = sd_mode
bb.g.requires_grad_(False).eval()
del ck
gc.collect()
lp = HalfLPIPS(dev)
lp.fn.requires_grad_(False)


@torch.no_grad()
def dec(z):  # [K,N,D] -> [K,3,256,256] in [-1,1]
    return torch.cat([bb.decode(z[i:i + 33], 0.0) for i in range(0, z.shape[0], 33)]).float().clamp(-1, 1)


pix_move = lambda x: (x[1:T + 1] - x[:1]).abs().mean(dim=(1, 2, 3)) / 2  # [T], as the trainers' validation


def to_u8(x):
    return ((x + 1) * 127.5).round().clamp(0, 255).to(torch.uint8).cpu()


def ffmpeg(v, path):
    """v uint8 [33,H,W,3] numpy -> mp4, 8 fps, h264 yuv420p crf 18, faststart (tmp + replace)."""
    tmp = f"{path}.{os.getpid()}.tmp.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{v.shape[2]}x{v.shape[1]}",
                    "-framerate", "8", "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", "18", "-pix_fmt", "yuv420p",
                    "-movflags", "+faststart", "-r", "8", tmp], input=v.tobytes(), check=True)
    os.replace(tmp, path)


def write_strip(rows_, path):
    """rows: list of uint8 [33,3,256,256] (windows) -> side by side."""
    ffmpeg(torch.cat(list(rows_), dim=3).permute(0, 2, 3, 1).contiguous().numpy(), path)


def write_grid(grid, path):
    """grid: list (samples) of lists (windows) of uint8 [33,3,256,256] -> rows = samples, columns = windows."""
    ffmpeg(torch.cat([torch.cat(list(r), dim=3) for r in grid], dim=2).permute(0, 2, 3, 1).contiguous().numpy(), path)


def seed_of(s, si, b):
    return ((a.seed * 1009 + s) * 1_000_003 + 100 * si + b) % (2**63 - 1)


renders = []
kT = torch.arange(1, T + 1, device=dev)
with torch.no_grad():
    for si, (split, ws) in enumerate(splits.items()):
        ts = time.time()
        z = Z[split].to(dev)
        real_u8 = R[split]
        real = real_u8.to(dev).float() / 127.5 - 1
        nW, S = len(ws), a.n_samples
        grid = [[None] * nW for _ in range(S)]
        lps = np.zeros((S, nW))
        geo = np.zeros((S, nW))
        mv = np.zeros(S)
        rmv, tmv, tl, fl, div = 0.0, 0.0, [], [], []
        rows_t = []
        for b in range(nW):
            z0 = z[b, 0]
            zr = z0[None].expand(T, *z0.shape).contiguous()
            zs = []
            for s in range(S):
                g = torch.Generator(device=dev).manual_seed(seed_of(s, si, b))
                zh, _ = net.sample(zr, kT, FrameFlowPF.noise(zr, sigma, g), chunk=T, **sk)
                zh = zh.float()
                zs.append(zh)
                x = dec(torch.cat([z[b, :1], zh]))  # decoded z0 + 32 samples (metrics exactly as the trainer's validation)
                lps[s, b] = float(lp.full(x[1:], real[b, 1:]).mean())
                geo[s, b] = float(geo_deg(zh, z[b, 1:]).mean())
                mv[s] += float(pix_move(x).sum())
                grid[s][b] = torch.cat([real_u8[b, :1], to_u8(x[1:])])  # display: REAL frame 0 + 32 sampled
                if s == 0:
                    fl.append(float(lp.full(x[:1].expand(T, -1, -1, -1), real[b, 1:]).mean()))
            rmv += float(pix_move(real[b]).sum())
            div.append(float(np.mean([float(geo_deg(zs[i], zs[j]).mean()) for i, j in itertools.combinations(range(S), 2)]))
                       if S > 1 else 0.0)
            if a.truth:
                xt = dec(z[b])
                tl.append(float(lp.full(xt[1:], real[b, 1:]).mean()))
                tmv += float(pix_move(xt).sum())
                rows_t.append(torch.cat([real_u8[b, :1], to_u8(xt[1:])]))
        files = []
        for s in range(S):
            fn = f"{label}_step{step:05d}_{split}_s{s}.mp4"
            write_strip(grid[s], osp.join(OUT, fn))
            files.append(fn)
        gfn = f"{label}_step{step:05d}_{split}_grid.mp4"
        write_grid(grid, osp.join(OUT, gfn))
        r = {"label": label, "step": step, "split": split, "files": files, "grid_file": gfn, "ckpt": osp.abspath(ck_path),
             "sampler": sk, "sigma": sigma, "n_samples": S, "seeds": [[seed_of(s, si, b) for b in range(nW)] for s in range(S)],
             "lpips_per_sample": [round(float(v), 5) for v in lps.mean(1)],
             "motion_ratio_per_sample": [round(float(v) / max(rmv, 1e-12), 4) for v in mv],
             "geo_err_per_sample": [round(float(v), 4) for v in geo.mean(1)],
             "lpips": round(float(lps.mean()), 5), "motion_ratio": round(float(mv.mean()) / max(rmv, 1e-12), 4),
             "geo_err": round(float(geo.mean()), 4), "best_of_n_geo_err": round(float(geo.min(0).mean()), 4),
             "lpips_per_window": [[round(float(v), 4) for v in row] for row in lps],
             "geo_err_per_window": [[round(float(v), 4) for v in row] for row in geo],
             "diversity_deg_per_window": [round(v, 4) for v in div], "diversity_deg": round(float(np.mean(div)), 4),
             "freeze_lpips": round(float(np.mean(fl)), 5)}
        if a.truth:
            tfn = f"truth_{label}_step{step:05d}_{split}.mp4"
            write_strip(rows_t, osp.join(OUT, tfn))
            r |= {"truth_file": tfn, "truth_lpips": round(float(np.mean(tl)), 5), "truth_motion_ratio": round(tmv / max(rmv, 1e-12), 4)}
        rp = osp.join(OUT, f"real_{split}.mp4")
        if not osp.exists(rp):
            write_strip([real_u8[b] for b in range(nW)], rp)
        r |= {"real_file": f"real_{split}.mp4", "rendered_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "render_s": round(time.time() - ts, 1)}
        renders.append(r)
        log(f"{split}: lpips {r['lpips']:.4f} per sample {r['lpips_per_sample']} (freeze {r['freeze_lpips']:.4f}, truth "
            f"{r.get('truth_lpips', float('nan')):.4f}) motion {r['motion_ratio']:.3f}x geo {r['geo_err']:.3f} deg (best-of-{S} "
            f"{r['best_of_n_geo_err']:.3f}) diversity {r['diversity_deg']:.3f} deg -> {gfn} ({r['render_s']:.0f} s)")

# ------------------------------------------------------------------------------------------------ ff_pf.json (locked)
with open(LOCK, "w") as lk:
    fcntl.flock(lk, fcntl.LOCK_EX)
    pj = read_pj()
    pj["windows"] = [{"col": i, "split": s, "id": w["id"], "video_id": w["video_id"], "chunk_idx": w.get("chunk_idx"),
                      "first_frame": w["first_frame"], "desc": w.get("desc", "")} for s, ws in splits.items() for i, w in enumerate(ws)]
    pj["notes"] = [
        "Display only: test windows never feed back into training or checkpoint selection.",
        "Strips: windows side by side (column order = windows[].col per split), 256 px per window, 33 frames, 8 fps. "
        "_s<j> = sample j; _grid = all samples stacked (rows = samples).",
        "Frame 0 of every strip is the REAL frame 0; frames 1-32 are decoded FrameFlow-PF samples (EMA net, all k = 1..32 "
        "sampled from z0 in one batch from fixed-seed noise, Heun + CFG as 'sampler'), decoded with the run's jointly "
        "fine-tuned decoder from the same checkpoint. truth_* = decoded encoder latents with that same decoder.",
        "Metrics: lpips = decoded LPIPS vs real over frames 1-32 (mean over samples and windows); motion_ratio = pixel motion "
        "|x_k - x_0| predicted / real; geo_err = mean geodesic angle (deg) to the encoder latents; best_of_n_geo_err = per "
        "window the best sample; diversity_deg = mean pairwise geodesic angle between the samples of a window.",
    ]
    rs = [r for r in pj.get("renders", []) if not (r["label"] == label and r["step"] == step)]
    pj["renders"] = sorted(rs + renders, key=lambda r: (r["label"], r["step"], r["split"]))
    tmp = PJ + ".tmp"
    json.dump(pj, open(tmp, "w"), indent=1)
    os.replace(tmp, PJ)
log(f"DONE {label} step {step}: total {time.time() - t_start:.0f} s")
os._exit(0)
