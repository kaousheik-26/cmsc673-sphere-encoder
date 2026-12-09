"""Training-progress renders of the Animal Kingdom big runs (FrameNet-ST / FrameFlow-ST) on the 10 fixed showcase windows.

DISPLAY ONLY. Reads <run>/state.pt (read-only; the trainer replaces it atomically every ~10 min), takes the EMA weights,
predicts the 32 future frames of each showcase window from its z0 exactly as scripts/train_ak.py validation does
(sample_clip: FrameNet = one deterministic pass; FrameFlow = x-prediction Euler sampler, --val_steps / --val_guidance /
--val_temp of the run, ONE sample per window with a FIXED per-window seed crc32("<video_id>_<chunk_idx>") so the same
noise is used at every milestone), decodes with the run's frozen SE2 decoder (dec_job / dec_ckpt / dec_dev_dir) and
writes one strip mp4 per split (5 windows side by side, 1280x256, 33 frames, 8 fps, h264 yuv420p crf 18, faststart).
Frame 0 of every row is the REAL frame 0 (so real / truth / every milestone start identically). Test windows are never
used for training or checkpoint selection; nothing here writes into the run directory.

Outputs (under --out_root, default _setup/ucf/page/videos_ak):
  progress/<model>/step<NNNNN>_<split>.mp4      NNNNN = the actual step stored in state.pt
  real_<split>.mp4, truth_<split>.mp4           once (real frames; decoded encoder latents = SE2 reconstruction ceiling)
  progress.json                                 {"windows": [...], "renders": [...], "baselines": {...}, "notes": [...]}
  progress/<model>/LAST_STEP                    last rendered step (read by _setup/ucf/ak_progress.sh)

  python 04_video_generation/scripts/ak_progress_render.py --run /fs/gamma-projects/audio/aryanvib/ak_runs/framenet_st --model framenet
"""
import argparse
import fcntl
import gc
import io
import json
import os
import os.path as osp
import subprocess
import sys
import time
import zlib

import numpy as np
import torch

VID = osp.dirname(osp.dirname(osp.abspath(__file__)))  # <repo>/04_video_generation: spherevideo/, halfsphere/, scripts/
REPO = osp.dirname(VID)  # repository root: sphere/, workspace/, _setup/ (repo-relative paths resolve here)
sys.path.insert(0, REPO)
sys.path.insert(0, VID)
sys.path.insert(0, osp.join(VID, "scripts"))
from ak_frames import load_window  # noqa: E402
from spherevideo.baselines import geo_deg  # noqa: E402
from spherevideo.frameflow import FrameFlow, XPred  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--run", required=True)
p.add_argument("--model", required=True, choices=["framenet", "frameflow"])
p.add_argument("--showcase", default=osp.join(REPO, "_setup/ucf/paper/review/ak_showcase/showcase.json"))
p.add_argument("--out_root", default=osp.join(REPO, "_setup/ucf/page/videos_ak"))
p.add_argument("--latent_dir", default="/fs/gamma-projects/audio/aryanvib/datasets/animal_kingdom/se2_base256_fps8")
p.add_argument("--min_step", type=int, default=-1, help="exit 3 (no render) if the state's step is below this")
p.add_argument("--force", type=int, default=0, help="re-render even if (model, step) is already in progress.json")
p.add_argument("--retries", type=int, default=30)
p.add_argument("--ckpt", required=True, help="fp16 EMA checkpoint (ckpt/top/step_*.pt or ckpt/final.pt)")
p.add_argument("--label", required=True, help="e.g. best or latest; outputs go to <out_root>/ckpts/<model>/<label>_step<NNNNN>_<split>.mp4")
a = p.parse_args()
os.chdir(REPO)  # decoder / LPIPS paths are relative to the repo
T = 32
t_start = time.time()
dev = torch.device("cuda")
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


def log(msg):
    print(f"{time.strftime('%F %T')} [{a.model}] {msg}", flush=True)


# ------------------------------------------------------------------------------------------------ windows (CPU)
W = json.load(open(a.showcase))
splits = {s: [w for w in W if w["split"] == s] for s in ("train", "test")}
assert all(len(v) == 5 for v in splits.values()), {k: len(v) for k, v in splits.items()}
mm = {}


def latents(w):
    if w["shard"] not in mm:
        path = osp.join(a.latent_dir, w["shard"], "latents.f16")
        mm[w["shard"]] = np.memmap(path, dtype=np.float16, mode="r", shape=(osp.getsize(path) // (256 * 384 * 2), 256, 384))
    o = int(w["offset"])
    return torch.from_numpy(np.array(mm[w["shard"]][o:o + T + 1])).float()  # [33,256,384]


Z = {s: torch.stack([latents(w) for w in ws]) for s, ws in splits.items()}  # [5,33,N,D]
R = {s: torch.stack([load_window(w["video_id"], int(w["first_frame"]), range(T + 1)) for w in ws]) for s, ws in splits.items()}  # uint8 [5,33,3,256,256]
seed_of = lambda w: zlib.crc32(f"{w['video_id']}_{w['chunk_idx']}".encode())


# ------------------------------------------------------------------------------------------------ state.pt (retry)
def load_state(path):
    """Whole file into memory, then torch.load. The trainer may os.replace it mid-read (NFS: ESTALE / short read):
    any error -> wait and retry."""
    last = None
    for i in range(a.retries):
        try:
            st = os.stat(path)
            with open(path, "rb") as fh:
                buf = fh.read()
            if len(buf) != st.st_size:
                raise IOError(f"short read {len(buf)} / {st.st_size}")
            s = torch.load(io.BytesIO(buf), map_location="cpu", weights_only=False)
            del buf
            return s
        except Exception as ex:  # noqa: BLE001
            last = ex
            log(f"state read failed ({ex!r}); retry {i + 1}/{a.retries} in 20 s")
            gc.collect()
            time.sleep(20)
    raise SystemExit(f"could not read {path}: {last!r}")


t0 = time.time()
state = torch.load(a.ckpt, map_location="cpu", weights_only=False); state["ema"] = {k: (v.float() if v.is_floating_point() else v) for k, v in state["net"].items()}
step, s_k, rargs = int(state["step"]), state["s_k"], dict(state["args"])
ema_sd = state["ema"]
del state
gc.collect()
t_load = time.time() - t0
log(f"state step {step} loaded in {t_load:.0f} s (model arg {rargs['model']})")
assert (rargs["model"] == "flow") == (a.model == "frameflow"), (rargs["model"], a.model)
FLOW = rargs["model"] == "flow"
if step < a.min_step:
    log(f"step {step} < min_step {a.min_step}: nothing rendered")
    sys.exit(3)

OUT = a.out_root
PD = osp.join(OUT, "ckpts", a.model)
os.makedirs(PD, exist_ok=True)
PJ = osp.join(OUT, "ckpts.json")
LOCK = osp.join(OUT, ".progress.lock")


def read_pj():
    return json.load(open(PJ)) if osp.exists(PJ) else {}


if not a.force and any(r["model"] == a.model and r["step"] == step for r in read_pj().get("renders", [])):
    log(f"step {step} already rendered: skip")
    open(osp.join(PD, "LAST_STEP"), "w").write(f"{step}\n")
    sys.exit(0)

# ------------------------------------------------------------------------------------------------ model (as train_ak.build(0.0))
ff = FrameFlow(s_k, aug_max=0.0, cond_drop=rargs["cond_drop"] if FLOW else 0.0, tau_mode="logit", noise_rho=rargs["noise_rho"],
               cons_w=0.0, mode=rargs["model"], tau_uniform_frac=rargs["tau_uniform_frac"], grad_ckpt=False,
               patch=rargs["patch"], width=rargs["width"], depth=rargs["depth"], heads=rargs["heads"], dropout=0.0)
ff.load_state_dict(ema_sd)
del ema_sd
gc.collect()
ff = ff.to(dev).eval().requires_grad_(False)

from halfsphere.backbone import SE2Backbone  # noqa: E402
from halfsphere.metrics import HalfLPIPS  # noqa: E402

bb = SE2Backbone.from_checkpoint(rargs["dec_job"], ckpt_fname=rargs["dec_ckpt"], dev_dir=rargs["dec_dev_dir"], device=dev,
                                 compute_dtype=torch.bfloat16 if rargs.get("pix_bf16", 1) else torch.float32)
bb.g.requires_grad_(False)
bb.g.encoder = None
lp = HalfLPIPS(dev)
lp.fn.requires_grad_(False)


@torch.no_grad()
def sample_clip(z0, seeds):  # = train_ak.sample_clip
    if not FLOW:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return ff.sample(z0, T).float()
    gens = [torch.Generator(device=z0.device).manual_seed(int(s)) for s in seeds]
    x0 = rargs["sigma"] * ff.noise(z0, T, gens)
    net = ff.net
    ff.net = XPred(net, rargs["clamp"])
    try:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return ff.sample(z0, T, steps=rargs["val_steps"], guidance=rargs["val_guidance"], x0=x0, temp=rargs["val_temp"]).float()
    finally:
        ff.net = net


@torch.no_grad()
def dec(z):  # [K,N,D] -> [K,3,256,256] in [-1,1]
    return torch.cat([bb.decode(z[i:i + 33], 0.0) for i in range(0, z.shape[0], 33)]).float().clamp(-1, 1)


pix_move = lambda x: (x[1:T + 1] - x[:1]).abs().mean(dim=(1, 2, 3)) / 2  # [T], as train_ak.evaluate


def to_u8(x):  # [-1,1] float -> uint8 (same scale as frames / 127.5 - 1)
    return ((x + 1) * 127.5).round().clamp(0, 255).to(torch.uint8).cpu()


def write_strip(rows, path):
    """rows: list of 5 uint8 [33,3,256,256] -> 1280x256 mp4, 8 fps, h264 yuv420p crf 18, faststart (tmp + replace)."""
    strip = torch.cat(list(rows), dim=3).permute(0, 2, 3, 1).contiguous().numpy()  # [33,256,1280,3]
    tmp = f"{path}.{os.getpid()}.tmp.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{strip.shape[2]}x{strip.shape[1]}",
                    "-framerate", "8", "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", "18", "-pix_fmt", "yuv420p",
                    "-movflags", "+faststart", "-r", "8", tmp], input=strip.tobytes(), check=True)
    os.replace(tmp, path)


renders, baselines = [], {}
for split, ws in splits.items():
    ts = time.time()
    z = Z[split].to(dev)
    real_u8 = R[split]
    real = real_u8.to(dev).float() / 127.5 - 1
    zh = sample_clip(z[:, 0], [seed_of(w) for w in ws])  # [5,T,N,D]
    rows, lps, mv, rmv, geo = [], [], 0.0, 0.0, []
    for b in range(len(ws)):
        x = dec(torch.cat([z[b, :1], zh[b]]))  # decoded frame 0 + 32 predicted (metrics: exactly as train_ak.evaluate)
        lps.append(float(lp.full(x[1:], real[b, 1:]).mean()))
        mv += float(pix_move(x).sum())
        rmv += float(pix_move(real[b]).sum())
        geo.append(float(geo_deg(zh[b], z[b, 1:]).mean()))
        rows.append(torch.cat([real_u8[b, :1], to_u8(x[1:])]))  # display: REAL frame 0 + 32 predicted
    fn = f"{a.label}_step{step:05d}_{split}.mp4"
    write_strip(rows, osp.join(PD, fn))
    renders.append({"model": a.model, "step": step, "split": split, "file": f"ckpts/{a.model}/{fn}", "label": a.label,
                    "lpips": round(float(np.mean(lps)), 5), "motion_ratio": round(mv / max(rmv, 1e-12), 4),
                    "geo_err": round(float(np.mean(geo)), 4), "lpips_per_window": [round(v, 4) for v in lps],
                    "rendered_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "render_s": round(time.time() - ts, 1)})
    log(f"{split}: lpips {renders[-1]['lpips']:.4f} motion {renders[-1]['motion_ratio']:.3f}x geo {renders[-1]['geo_err']:.3f} deg "
        f"-> {fn} ({time.time() - ts:.0f} s)")
    # once: real frames + decoded encoder latents (SE2 reconstruction ceiling), same layout, real frame 0
    for kind in ("real", "truth"):
        path = osp.join(OUT, f"{kind}_{split}.mp4")
        if osp.exists(path):
            continue
        if kind == "real":
            write_strip([real_u8[b] for b in range(len(ws))], path)
        else:
            trows, tl, tm, fl = [], [], 0.0, []
            for b in range(len(ws)):
                xt = dec(z[b])  # decoded encoder latents, frames 0..32
                tl.append(float(lp.full(xt[1:], real[b, 1:]).mean()))
                tm += float(pix_move(xt).sum())
                fl.append(float(lp.full(xt[:1].expand(T, -1, -1, -1), real[b, 1:]).mean()))
                trows.append(torch.cat([real_u8[b, :1], to_u8(xt[1:])]))
            write_strip(trows, path)
            baselines[split] = {"truth_lpips": round(float(np.mean(tl)), 5), "truth_motion_ratio": round(tm / max(rmv, 1e-12), 4),
                                "freeze_lpips": round(float(np.mean(fl)), 5), "truth_file": f"truth_{split}.mp4", "real_file": f"real_{split}.mp4"}
        log(f"wrote {kind}_{split}.mp4")

# ------------------------------------------------------------------------------------------------ progress.json (locked)
with open(LOCK, "w") as lk:
    fcntl.flock(lk, fcntl.LOCK_EX)
    pj = read_pj()
    pj["windows"] = [{"col": i, "split": w["split"], "id": w["id"], "video_id": w["video_id"], "chunk_idx": w["chunk_idx"],
                      "first_frame": w["first_frame"], "desc": w["desc"], "seed": seed_of(w)}
                     for s in ("train", "test") for i, w in enumerate(splits[s])]
    pj["notes"] = [
        "Display only: test windows never feed back into training or checkpoint selection.",
        "Strips: 5 windows side by side (column order = windows[].col per split), 1280x256, 33 frames, 8 fps.",
        "Frame 0 of EVERY strip (predictions, truth, real) is the REAL frame 0, so all rows start identically; "
        "frames 1-32 are the decoded predictions (truth = decoded encoder latents = SE2 reconstruction ceiling).",
        "Weights: EMA from state.pt at the given step. FrameFlow: x-prediction Euler sampler as train_ak.py validation "
        "(val_steps / val_guidance / val_temp of the run), ONE sample per window, fixed seed = crc32('<video_id>_<chunk_idx>') "
        "(same noise at every milestone). FrameNet: one deterministic pass.",
        "Metrics per split (5 windows): lpips = decoded LPIPS vs real, mean over frames 1-32 and windows; motion_ratio = "
        "pixel motion |x_k - x_0| summed over frames/windows, predicted (frame 0 = decoded z0, as train_ak.py) / real; "
        "geo_err = mean geodesic angle (deg) between predicted and encoder latents over frames 1-32.",
    ]
    pj.setdefault("baselines", {}).update(baselines)
    rs = [r for r in pj.get("renders", []) if not (r["model"] == a.model and r["step"] == step)]
    pj["renders"] = sorted(rs + renders, key=lambda r: (r["model"], r["step"], r["split"]))
    tmp = PJ + ".tmp"
    json.dump(pj, open(tmp, "w"), indent=1)
    os.replace(tmp, PJ)
open(osp.join(PD, "LAST_STEP"), "w").write(f"{step}\n")
log(f"DONE step {step}: total {time.time() - t_start:.0f} s (state load {t_load:.0f} s)")
