"""Re-encode refinement VIDEOS (variant a0) of the 10 AK showcase windows for the project page. DISPLAY ONLY.

Same chain as scripts/review/ak_reencode.py variant a0 (its bb / enc / dec are imported and reused):
    z_0 = latents (truth = stored encoder latents; FrameNet = one deterministic pass from z0), x_0 = D(z_0, 0)
    x_n = D(E(x_{n-1}), 0)       n = 1..4, frame 0 (decoded z0) refined the same way as frames 1..32
Model loading = ak_reencode.load (EMA fp16 ckpt -> float), FrameNet sampling = ak_ckpt_render.sample_clip (bf16 autocast),
strip writer = ak_ckpt_render.write_strip (5 windows side by side, 1280x256, 33 frames, 8 fps, h264 yuv420p crf 18,
faststart). Displayed frame 0 = REAL frame 0 (as real_/truth_<split>.mp4). LPIPS = HalfLPIPS.full vs real, frames 1..32,
mean per window then over the 5 windows.

Outputs: _setup/ucf/page/videos_ak/reencode/<input>_n<n>_<split>.mp4 + reencode.json

  python 04_video_generation/scripts/review/ak_reencode_videos.py
"""
import json
import os
import os.path as osp
import subprocess
import sys
import time

import numpy as np
import torch

VID = osp.dirname(osp.dirname(osp.dirname(osp.abspath(__file__))))  # <repo>/04_video_generation: spherevideo/, halfsphere/, scripts/
REPO = osp.dirname(VID)  # repository root: sphere/, workspace/, _setup/ (repo-relative paths resolve here)
OUT = osp.join(REPO, "_setup/ucf/page/videos_ak/reencode")
SHOW = osp.join(REPO, "_setup/ucf/paper/review/ak_showcase/showcase.json")
CK = {"fn_best": "/fs/gamma-projects/audio/aryanvib/ak_runs/framenet_st/ckpt/top/step_00004000.pt",
      "fn_latest": "/fs/gamma-projects/audio/aryanvib/ak_runs/framenet_st/ckpt/final.pt"}
PASSES = {"truth": [0, 1, 2, 4], "fn_best": [0, 1, 2, 4], "fn_latest": [0, 2, 4]}

# ak_reencode parses args at import: point its (unused) out dir at a scratch path so nothing in the repo is touched
_argv = sys.argv
sys.argv = [osp.join(VID, "scripts/review/ak_reencode.py"), "--out", os.environ.get("RE_SCRATCH", "/tmp/ak_reencode_videos_unused")]
sys.path.insert(0, osp.join(VID, "scripts", "review"))
os.chdir(REPO)
import ak_reencode as AR  # noqa: E402  (bb, enc, dec, load; TF32 off; encoder fp32, decoder bf16)
sys.argv = _argv
from ak_frames import load_window  # noqa: E402
from halfsphere.metrics import HalfLPIPS  # noqa: E402

T = 32
dev = AR.dev
os.makedirs(OUT, exist_ok=True)


def latents(w):  # as ak_ckpt_render.latents
    return AR.latents({"shard": w["shard"], "offset": int(w["offset"])})


@torch.no_grad()
def fn_sample(ff, z0):  # = ak_ckpt_render.sample_clip (FrameNet: one deterministic pass)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return ff.sample(z0, T).float()


def to_u8(x):
    return ((x + 1) * 127.5).round().clamp(0, 255).to(torch.uint8).cpu()


def write_strip(rows, path):  # = ak_ckpt_render.write_strip
    strip = torch.cat(list(rows), dim=3).permute(0, 2, 3, 1).contiguous().numpy()  # [33,256,1280,3]
    tmp = f"{path}.{os.getpid()}.tmp.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{strip.shape[2]}x{strip.shape[1]}",
                    "-framerate", "8", "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", "18", "-pix_fmt", "yuv420p",
                    "-movflags", "+faststart", "-r", "8", tmp], input=strip.tobytes(), check=True)
    os.replace(tmp, path)


def main():
    t0 = time.time()
    W = json.load(open(SHOW))
    splits = {s: [w for w in W if w["split"] == s] for s in ("train", "test")}
    assert all(len(v) == 5 for v in splits.values())
    lp = HalfLPIPS(AR.dev)
    lp.fn.requires_grad_(False)
    models, info = {}, {}
    for name, path in CK.items():
        m, ar, step = AR.load(path)
        assert ar["model"] == "framenet", ar["model"]
        models[name] = m
        info[name] = {"ckpt": path, "step": step}
        print(name, info[name], flush=True)
    files = []
    for split, ws in splits.items():
        Z = torch.stack([latents(w) for w in ws]).to(dev)  # [5,33,N,D]
        R = torch.stack([load_window(w["video_id"], int(w["first_frame"]), range(T + 1)) for w in ws])  # uint8
        real = R.to(dev).float() / 127.5 - 1
        zin = {"truth": Z}
        for name, m in models.items():
            zin[name] = torch.cat([Z[:, :1], fn_sample(m, Z[:, 0])], dim=1)  # [5,33,N,D], frame 0 = encoder z0
        for inp, ns in PASSES.items():
            rows = {n: [] for n in ns}
            lps = {n: [] for n in ns}
            for b in range(len(ws)):
                x = AR.dec(zin[inp][b], 0.0)
                for n in range(max(ns) + 1):
                    if n > 0:
                        x = AR.dec(AR.enc(x), 0.0)  # variant a0
                    if n in ns:
                        lps[n].append(float(lp.full(x[1:], real[b, 1:]).mean()))
                        rows[n].append(torch.cat([R[b, :1], to_u8(x[1:])]))  # display: REAL frame 0
            for n in ns:
                fn = f"{inp}_n{n}_{split}.mp4"
                write_strip(rows[n], osp.join(OUT, fn))
                files.append({"file": fn, "input": inp, "n": n, "split": split, "lpips": round(float(np.mean(lps[n])), 5),
                              "lpips_per_window": [round(v, 4) for v in lps[n]]})
                print(f"{fn}: lpips {files[-1]['lpips']:.4f} ({time.time() - t0:.0f} s)", flush=True)
    res = {"experiment": "re-encode refinement, variant a0: x_n = D(E(x_{n-1}), 0), n passes through the frozen SE2 encoder+decoder "
                         "(scripts/review/ak_reencode.py chain; encoder fp32, decoder bf16, clamp(-1,1))",
           "se2": "sphere2-base-imagenet-256px/ep0299.pth",
           "inputs": {"truth": "decoded stored encoder latents", "fn_best": f"FrameNet best (step {info['fn_best']['step']})",
                      "fn_latest": f"FrameNet latest (final.pt, step {info['fn_latest']['step']})"},
           "models": info,
           "windows": [{"col": i, "split": w["split"], "id": w["id"], "video_id": w["video_id"], "chunk_idx": w["chunk_idx"],
                        "first_frame": w["first_frame"], "desc": w["desc"]} for s in ("train", "test") for i, w in enumerate(splits[s])],
           "notes": ["Strips as videos_ak/real_<split>.mp4: 5 windows side by side, 1280x256, 33 frames, 8 fps, h264 yuv420p, faststart.",
                     "Frame 0 shown = REAL frame 0; frames 1-32 = decoded after n re-encode passes (frame 0 refined too, not shown).",
                     "lpips = HalfLPIPS.full vs real frames 1-32, mean per window then over the 5 windows (lpips_per_window in col order)."],
           "files": files, "runtime_s": round(time.time() - t0, 1)}
    json.dump(res, open(osp.join(OUT, "reencode.json"), "w"), indent=1)
    print(f"done {time.time() - t0:.0f} s -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
