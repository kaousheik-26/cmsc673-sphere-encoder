"""Synthetic animal clips with Wan2.1-T2V-1.3B (diffusers), for the later real-vs-synthetic data study.
Work queue over prompts.txt: a worker claims prompt i by mkdir claims/i, writes videos/{i:05d}.mp4 (81 frames, 16 fps,
480x832 = ~5 s) + videos/{i:05d}.json, any number of workers on any GPUs. Stops when no prompt is left.
  CUDA_VISIBLE_DEVICES=0 python gen_wan.py [--steps 30]"""
import argparse
import json
import os
import os.path as osp
import subprocess
import sys
import time
import types

import numpy as np
import torch

p = argparse.ArgumentParser()
p.add_argument("--out", default=osp.dirname(osp.abspath(__file__)))
p.add_argument("--model", default="Wan-AI/Wan2.1-T2V-1.3B-Diffusers")
p.add_argument("--steps", type=int, default=30)
p.add_argument("--guidance", type=float, default=5.0)
p.add_argument("--frames", type=int, default=81)
p.add_argument("--h", type=int, default=480)
p.add_argument("--w", type=int, default=832)
p.add_argument("--stale_min", type=float, default=40)
args = p.parse_args()

import diffusers.pipelines.wan.pipeline_wan as pw  # ftfy is optional in this env: identity fix_text
if not hasattr(pw, "ftfy"):
    pw.ftfy = types.SimpleNamespace(fix_text=lambda s: s)
from diffusers import AutoencoderKLWan, WanPipeline
from diffusers.schedulers.scheduling_unipc_multistep import UniPCMultistepScheduler

NEG = ("Bright tones, overexposed, static, blurred details, subtitles, style, works, paintings, images, static, overall gray, "
       "worst quality, low quality, JPEG compression residue, ugly, incomplete, extra fingers, poorly drawn, deformed, "
       "disfigured, misshapen limbs, fused fingers, still picture, messy background, three legs, many people in the background, walking backwards")
prompts = [l.strip() for l in open(osp.join(args.out, "prompts.txt")) if l.strip()]
os.makedirs(osp.join(args.out, "claims"), exist_ok=True)
os.makedirs(osp.join(args.out, "videos"), exist_ok=True)
me = f"{os.uname().nodename}:{os.getpid()}:{os.environ.get('CUDA_VISIBLE_DEVICES', '')}"

vae = AutoencoderKLWan.from_pretrained(args.model, subfolder="vae", torch_dtype=torch.float32)
pipe = WanPipeline.from_pretrained(args.model, vae=vae, torch_dtype=torch.bfloat16)
pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config, flow_shift=3.0)  # 3.0 for 480p
if torch.cuda.get_device_properties(0).total_memory < 40e9:
    pipe.enable_model_cpu_offload()  # 24 GB cards: text encoder / VAE moved on demand
else:
    pipe.to("cuda")
pipe.set_progress_bar_config(disable=True)


def claim(i):
    cd = osp.join(args.out, "claims", f"{i:05d}")
    if osp.exists(osp.join(args.out, "videos", f"{i:05d}.json")):
        return False
    try:
        os.mkdir(cd)
    except FileExistsError:
        try:
            if time.time() - osp.getmtime(cd) < 60 * args.stale_min:
                return False
            os.rename(cd, cd + f".stale{int(time.time())}")
            os.mkdir(cd)
        except OSError:
            return False
    open(osp.join(cd, "owner"), "w").write(me)
    return True


def write_mp4(frames, path, fps=16):
    h, w = frames.shape[1:3]
    cmd = [os.environ.get("FFMPEG", "/fs/nexus-projects/brain_project/miniconda3/envs/sphere2/bin/ffmpeg"), "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps),
           "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "16", "-movflags", "+faststart", path + ".tmp.mp4"]
    subprocess.run(cmd, input=frames.tobytes(), check=True)
    os.replace(path + ".tmp.mp4", path)


n, t0 = 0, time.time()
for i, pr in enumerate(prompts):
    if not claim(i):
        continue
    ts = time.time()
    g = torch.Generator(device="cuda").manual_seed(1000 + i)
    out = pipe(prompt=pr, negative_prompt=NEG, height=args.h, width=args.w, num_frames=args.frames, num_inference_steps=args.steps,
               guidance_scale=args.guidance, generator=g, output_type="np").frames[0]  # [F,H,W,3] float in [0,1]
    fr = (np.clip(out, 0, 1) * 255).round().astype(np.uint8)
    write_mp4(fr, osp.join(args.out, "videos", f"{i:05d}.mp4"))
    json.dump({"i": i, "prompt": pr, "seed": 1000 + i, "model": args.model, "steps": args.steps, "guidance": args.guidance,
               "frames": args.frames, "fps": 16, "h": args.h, "w": args.w, "by": me, "s": round(time.time() - ts, 1)},
              open(osp.join(args.out, "videos", f"{i:05d}.json"), "w"))
    n += 1
    print(f"{me}: video {i} in {time.time() - ts:.0f}s ({n} done, {n * 3600 / (time.time() - t0):.1f}/h)", flush=True)
print(f"{me}: no prompt left", flush=True)
