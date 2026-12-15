"""FrameNet-PF showcase strips (display only) for the project page, layout as scripts/ak_ckpt_render.py.

Windows (fixed before any results):
  train / test  the 10 showcase windows of _setup/ucf/paper/review/ak_showcase/showcase.json (5 train + 5 test);
  val           5 val windows, random.Random(0).sample(rows of manifest_final.csv with split == 'val', 5)
                (= the first 5 of scripts/review/pf_traj.py's 6 val windows).
Test windows are display only (never used for training or checkpoint selection); the full TEST evaluation is
scripts/eval_ak_pf.py --split test, run once at the end.

Model: the PF checkpoint (<run>/ckpt/best.pt | latest.pt | a path; fp16 EMA net + the jointly fine-tuned decoder; read
whole into memory with retries since the trainer replaces it atomically; nothing is written into the run dir).
Prediction: FrameNetPF.sample, all k = 1..32 of a window as ONE batch (bf16 autocast, tangent exp-map in fp32),
deterministic. Decoding: the run's fine-tuned decoder from the same checkpoint (attention kernel = the run's
--dec_sdpa, as its validation).

Outputs (--out_root, default _setup/ucf/page/videos_ak/pf):
  <label>_step<NNNNN>_<split>.mp4   5 windows side by side, 1280x256, 33 frames, 8 fps, h264 yuv420p crf 18, faststart;
                                    frame 0 = the REAL frame 0, frames 1..32 = decoded predictions
  truth_<label>_step<NNNNN>_<split>.mp4   (--truth 1) decoded encoder latents with the same (fine-tuned) decoder
  real_<split>.mp4                  once: the real frames
  pf.json                           {"windows", "renders": [per strip: lpips, motion_ratio, geo_err, per-window values,
                                    truth / freeze baselines with this decoder], "notes"} (file-locked update)

  python 04_video_generation/scripts/render_ak_pf_showcase.py --ckpt latest --label latest
  python 04_video_generation/scripts/render_ak_pf_showcase.py --ckpt best --label best
"""
import argparse
import csv
import fcntl
import gc
import io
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
from spherevideo.framenet_pf import FrameNetPF  # noqa: E402

RUNS = "/fs/gamma-projects/audio/aryanvib/ak_runs"
p = argparse.ArgumentParser()
p.add_argument("--run", default=f"{RUNS}/framenet_pf8")
p.add_argument("--ckpt", default="latest", help="'best' / 'latest' (= <run>/ckpt/<x>.pt) or a path")
p.add_argument("--label", default="", help="file label (default: the --ckpt spec, or 'ckpt' for a path)")
p.add_argument("--showcase", default=osp.join(REPO, "_setup/ucf/paper/review/ak_showcase/showcase.json"))
p.add_argument("--n_val", type=int, default=5)
p.add_argument("--out_root", default=osp.join(REPO, "_setup/ucf/page/videos_ak/pf"))
p.add_argument("--truth", type=int, default=1, help="also write the decoded-truth strips (this checkpoint's decoder)")
p.add_argument("--force", type=int, default=0, help="re-render even if (label, step) is already in pf.json")
p.add_argument("--retries", type=int, default=30)
a = p.parse_args()
os.chdir(REPO)  # decoder / LPIPS paths are relative to the repo
T = 32
t_start = time.time()
dev = torch.device("cuda")
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
label = a.label or (a.ckpt if a.ckpt in ("best", "latest") else "ckpt")


def log(msg):
    print(f"{time.strftime('%F %T')} [pf-render] {msg}", flush=True)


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
assert ck.get("model") == "framenet_pf", (ck_path, ck.get("model"))
step, rargs = int(ck["step"]), dict(ck["args"])
log(f"{ck_path}: step {step} loaded in {time.time() - t0:.0f} s")

OUT = a.out_root
os.makedirs(OUT, exist_ok=True)
PJ = osp.join(OUT, "pf.json")
LOCK = osp.join(OUT, ".pf.lock")
read_pj = lambda: json.load(open(PJ)) if osp.exists(PJ) else {}
if not a.force and any(r["label"] == label and r["step"] == step for r in read_pj().get("renders", [])):
    log(f"{label} step {step} already rendered: skip (--force 1 to redo)")
    sys.exit(0)

# ------------------------------------------------------------------------------------------------ windows (CPU)
LAT = rargs["latent_dir"]
FR = rargs["frames_dir"]
SC = json.load(open(a.showcase))
splits = {s: [dict(w, offset=int(w["offset"]), first_frame=int(w["first_frame"])) for w in SC if w["split"] == s] for s in ("train", "test")}
assert all(len(v) == 5 for v in splits.values()), {k: len(v) for k, v in splits.items()}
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
net = FrameNetPF(ck["s_k"], width=rargs["width"], depth=rargs["depth"], heads=rargs["heads"], param=rargs["param"], head_init=rargs["head_init"])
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


def write_strip(rows_, path):
    """rows: list of 5 uint8 [33,3,256,256] -> 1280x256 mp4, 8 fps, h264 yuv420p crf 18, faststart (tmp + replace)."""
    strip = torch.cat(list(rows_), dim=3).permute(0, 2, 3, 1).contiguous().numpy()
    tmp = f"{path}.{os.getpid()}.tmp.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{strip.shape[2]}x{strip.shape[1]}",
                    "-framerate", "8", "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", "18", "-pix_fmt", "yuv420p",
                    "-movflags", "+faststart", "-r", "8", tmp], input=strip.tobytes(), check=True)
    os.replace(tmp, path)


renders = []
with torch.no_grad():
    for split, ws in splits.items():
        ts = time.time()
        z = Z[split].to(dev)
        real_u8 = R[split]
        real = real_u8.to(dev).float() / 127.5 - 1
        rows_p, rows_t, lps, geo, tl, fl = [], [], [], [], [], []
        mv = tmv = rmv = 0.0
        for b in range(len(ws)):
            zh = net.sample(z[b:b + 1, 0], T, chunk=T)[0].float()  # all k = 1..32 as one batch
            x = dec(torch.cat([z[b, :1], zh]))  # decoded z0 + 32 predicted (metrics exactly as the trainer's validation)
            lps.append(float(lp.full(x[1:], real[b, 1:]).mean()))
            mv += float(pix_move(x).sum())
            rmv += float(pix_move(real[b]).sum())
            geo.append(float(geo_deg(zh, z[b, 1:]).mean()))
            fl.append(float(lp.full(x[:1].expand(T, -1, -1, -1), real[b, 1:]).mean()))
            rows_p.append(torch.cat([real_u8[b, :1], to_u8(x[1:])]))  # display: REAL frame 0 + 32 predicted
            if a.truth:
                xt = dec(z[b])
                tl.append(float(lp.full(xt[1:], real[b, 1:]).mean()))
                tmv += float(pix_move(xt).sum())
                rows_t.append(torch.cat([real_u8[b, :1], to_u8(xt[1:])]))
        fn = f"{label}_step{step:05d}_{split}.mp4"
        write_strip(rows_p, osp.join(OUT, fn))
        r = {"label": label, "step": step, "split": split, "file": f"pf/{fn}", "ckpt": osp.abspath(ck_path),
             "lpips": round(float(np.mean(lps)), 5), "motion_ratio": round(mv / max(rmv, 1e-12), 4),
             "geo_err": round(float(np.mean(geo)), 4), "lpips_per_window": [round(v, 4) for v in lps],
             "geo_err_per_window": [round(v, 4) for v in geo], "freeze_lpips": round(float(np.mean(fl)), 5)}
        if a.truth:
            tfn = f"truth_{label}_step{step:05d}_{split}.mp4"
            write_strip(rows_t, osp.join(OUT, tfn))
            r |= {"truth_file": f"pf/{tfn}", "truth_lpips": round(float(np.mean(tl)), 5), "truth_motion_ratio": round(tmv / max(rmv, 1e-12), 4)}
        rp = osp.join(OUT, f"real_{split}.mp4")
        if not osp.exists(rp):
            write_strip([real_u8[b] for b in range(len(ws))], rp)
        r |= {"real_file": f"pf/real_{split}.mp4", "rendered_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "render_s": round(time.time() - ts, 1)}
        renders.append(r)
        log(f"{split}: lpips {r['lpips']:.4f} (freeze {r['freeze_lpips']:.4f}, truth {r.get('truth_lpips', float('nan')):.4f}) "
            f"motion {r['motion_ratio']:.3f}x geo {r['geo_err']:.3f} deg -> {fn} ({r['render_s']:.0f} s)")

# ------------------------------------------------------------------------------------------------ pf.json (locked)
with open(LOCK, "w") as lk:
    fcntl.flock(lk, fcntl.LOCK_EX)
    pj = read_pj()
    pj["windows"] = [{"col": i, "split": s, "id": w["id"], "video_id": w["video_id"], "chunk_idx": w["chunk_idx"],
                      "first_frame": w["first_frame"], "desc": w["desc"]} for s in ("train", "test", "val") for i, w in enumerate(splits[s])]
    pj["notes"] = [
        "Display only: test windows (5 fixed showcase windows chosen before any results) never feed back into training or "
        "checkpoint selection; the full test evaluation runs once at the end (scripts/eval_ak_pf.py).",
        "Windows: train/test = _setup/ucf/paper/review/ak_showcase/showcase.json; val = random.Random(0).sample(manifest_final.csv "
        f"rows with split == 'val', {a.n_val}).",
        "Strips: 5 windows side by side (column order = windows[].col per split), 1280x256, 33 frames, 8 fps.",
        "Frame 0 of every strip is the REAL frame 0; frames 1-32 are the decoded FrameNet-PF predictions (EMA net, all k = 1..32 "
        "predicted from z0 in one batch, deterministic), decoded with the run's jointly fine-tuned decoder from the same checkpoint. "
        "truth_* = decoded encoder latents with that same decoder (reconstruction ceiling).",
        "Metrics per strip (5 windows): lpips = decoded LPIPS vs real over frames 1-32; motion_ratio = pixel motion |x_k - x_0| "
        "(frame 0 = decoded z0, as the trainer's validation) predicted / real; geo_err = mean geodesic angle (deg) to the encoder "
        "latents; freeze_lpips = decoded z0 repeated.",
    ]
    rs = [r for r in pj.get("renders", []) if not (r["label"] == label and r["step"] == step)]
    pj["renders"] = sorted(rs + renders, key=lambda r: (r["label"], r["step"], r["split"]))
    tmp = PJ + ".tmp"
    json.dump(pj, open(tmp, "w"), indent=1)
    os.replace(tmp, PJ)
log(f"DONE {label} step {step}: total {time.time() - t_start:.0f} s")
os._exit(0)
