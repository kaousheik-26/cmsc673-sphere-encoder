"""Wan2.2-TI2V-5B image-to-video baseline on chosen AK clips.
Frame 0 = first frame of the source clip, same preprocessing as our 256px frames (short side -> S, centre crop S x S)
but at S=704. Generates 49 frames at 24 fps (~2.0 s, the same horizon as our 17 frames at 8 fps), keeps every 3rd frame
(17 frames) and resizes to 256 for scoring. Queue over (clip, seed) via mkdir claims, so several GPUs can share it.
python gen_baseline.py <keys.tsv> <out_dir> [seeds]   keys.tsv: split \t video_id \t species \t prompt"""
import os
import os.path as osp
import subprocess
import sys

import numpy as np
import torch
from PIL import Image

FF = "/fs/nexus-projects/brain_project/miniconda3/envs/sphere2/bin/ffmpeg"
SRC = "/fs/gamma-projects/audio/aryanvib/datasets/animal_kingdom_ar/wv17_videos"
MODEL = "Wan-AI/Wan2.2-TI2V-5B-Diffusers"
S, NF, STEPS, CFG = 704, 49, 50, 5.0
NEG = ("Bright tones, overexposed, static, blurred details, subtitles, style, works, paintings, images, static, overall gray, "
       "worst quality, low quality, JPEG compression residue, ugly, incomplete, extra fingers, poorly drawn hands, poorly drawn faces, "
       "deformed, disfigured, misshapen limbs, fused fingers, still picture, messy background, three legs, many people in the background, walking backwards")

keys_path, out = sys.argv[1], sys.argv[2]
seeds = int(sys.argv[3]) if len(sys.argv) > 3 else 4
os.makedirs(osp.join(out, "claims"), exist_ok=True)
keys = [l.rstrip("\n").split("\t") for l in open(keys_path) if l.strip()]


def first_frame(vid):
    vf = f"scale={S}:{S}:force_original_aspect_ratio=increase:flags=bicubic,crop={S}:{S}"
    raw = subprocess.run([FF, "-v", "error", "-nostdin", "-i", osp.join(SRC, vid + ".mp4"), "-vf", vf, "-frames:v", "1",
                          "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
    return Image.fromarray(np.frombuffer(raw, np.uint8).reshape(S, S, 3))


pipe = None
for split, vid, species, prompt in keys:
    for s in range(seeds):
        tag = f"{split}_{vid}_s{s}"
        if osp.exists(osp.join(out, tag + ".npy")):
            continue
        try:
            os.mkdir(osp.join(out, "claims", tag))
        except FileExistsError:
            continue
        if pipe is None:
            import types
            import diffusers.pipelines.wan.pipeline_wan_i2v as pw  # ftfy is optional in this env: identity fix_text
            if not hasattr(pw, "ftfy"):
                pw.ftfy = types.SimpleNamespace(fix_text=lambda t: t)
            from diffusers import AutoencoderKLWan, WanImageToVideoPipeline
            vae = AutoencoderKLWan.from_pretrained(MODEL, subfolder="vae", torch_dtype=torch.float32)
            pipe = WanImageToVideoPipeline.from_pretrained(MODEL, vae=vae, torch_dtype=torch.bfloat16)
            if torch.cuda.get_device_properties(0).total_memory > 40e9:
                pipe.to("cuda")
            else:
                pipe.enable_model_cpu_offload()
        img = first_frame(vid)
        fr = pipe(image=img, prompt=prompt, negative_prompt=NEG, height=S, width=S, num_frames=NF, guidance_scale=CFG,
                  num_inference_steps=STEPS, generator=torch.Generator("cuda").manual_seed(1000 + s), output_type="np").frames[0]
        fr = (np.clip(fr, 0, 1) * 255).round().astype(np.uint8)  # [49, S, S, 3]
        sub = fr[::3][:17]
        small = np.stack([np.asarray(Image.fromarray(f).resize((256, 256), Image.BICUBIC)) for f in sub])
        np.save(osp.join(out, tag + ".npy"), small)
        subprocess.run([FF, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{S}x{S}", "-r", "24", "-i", "-",
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", osp.join(out, tag + ".mp4")], input=fr.tobytes(), check=True)
        print("done", tag, flush=True)
print("ALL_DONE", flush=True)
