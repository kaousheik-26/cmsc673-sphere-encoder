"""Side-by-side: real | stage-1 main run | stage-2 fine-tune (same seed, guidance 1.5) on chosen clips (frame 0 window).
python render_compare.py <main_ckpt> <s2_ckpt> <out.mp4> <split:video_id> ..."""
import os
import os.path as osp
import subprocess
import sys

import numpy as np
import torch

REPO = "/fs/gamma-projects/audio/aryanvib/cmsc673-sphere-encoder"
sys.path.insert(0, REPO)
sys.path.insert(0, osp.join(REPO, "scripts"))
os.chdir(REPO)
sys.argv, ARGV = [sys.argv[0], "--out", "/tmp/unused"], sys.argv
import train_ak_joint as tj
from ak_frames import load_window
from spherevideo.frameflow_joint import FrameFlowJoint

dev = torch.device("cuda")
nets = []
for pth in ARGV[1:3]:
    ck = torch.load(pth, map_location="cpu", weights_only=False)
    a = ck["args"]
    n = FrameFlowJoint(T=a["T"], width=a["width"], depth=a["depth"], heads=a["heads"]).to(dev).eval()
    n.load_state_dict({k: v.float() for k, v in ck["net"].items()})
    nets.append(n)
for k, v in a.items():
    setattr(tj.args, k, v)
W = tj.load_windows()
idx = {(s, w["video_id"]): w for s in W for w in W[s] if w["f0"] == 0}
from halfsphere.backbone import SE2Backbone
bb = SE2Backbone.from_checkpoint(a["dec_job"], ckpt_fname=a["dec_ckpt"], dev_dir=a["dec_dev_dir"], device=dev, compute_dtype=torch.bfloat16)
bb.g.encoder = None
bb.g.decoder.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in torch.load(a["dec_state"], map_location="cpu", weights_only=False)["dec"].items()})
bb.g.requires_grad_(False).eval()
dec = lambda z: torch.cat([bb.decode(z[i:i + 17], 0.0) for i in range(0, z.shape[0], 17)]).float().clamp(-1, 1)
lat = tj.Lat()
rows = []
with torch.no_grad():
    for i, key in enumerate(ARGV[4:]):
        s, vid = key.split(":")
        w = idx[(s, vid)]
        z = tj.window_latents(lat, w).to(dev).float()
        real = load_window(vid, 0, range(a["T"] + 1), root=a["frames_dir"]).to(dev).float() / 127.5 - 1
        x0 = dec(z[:1])
        cols = [real]
        for n in nets:
            zs = n.sample(z[:1], steps=30, guidance=1.5, rho=a["rho"], generator=torch.Generator(device=dev).manual_seed(4242 + i))[0]
            cols.append(torch.cat([x0, dec(zs)]))
        rows.append(torch.cat(cols, dim=3).cpu())
        print("done", key, flush=True)
v = torch.cat(rows, dim=2)
fr = ((v.permute(0, 2, 3, 1).numpy() + 1) * 127.5).clip(0, 255).astype(np.uint8)
h, w_ = fr.shape[1:3]
ff = "/fs/nexus-projects/brain_project/miniconda3/envs/sphere2/bin/ffmpeg"
font = "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans-Bold.ttf"
vf = ("pad=iw:ih+36:0:36:white," + ",".join(f"drawtext=fontfile={font}:text='{t}':x={j * 256 + 12}:y=9:fontsize=18:fontcolor=black"
                                          for j, t in enumerate(os.environ.get("LABELS", "Real|Stage 1 (main)|Stage 2 (fine-tune)").split("|"))))
subprocess.run([ff, "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w_}x{h}", "-r", "4", "-i", "-",
                "-vf", vf, "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", ARGV[3]], input=fr.tobytes(), check=True)
print("wrote", ARGV[3])
