"""Score + render ours vs Wan2.2-TI2V-5B on the chosen walking clips.
Per clip: real 17 frames (256 px, 8 fps), ours (4 seeds, guidance 1.5), Wan2.2 (4 seeds from out/*.npy), standing still.
LPIPS on frames 1..16 against the real clip: seed 0 and best of 4. Writes results.json and one mp4 per split
(grid: 2 clips across x 5 down; each clip = Real | Ours | Wan2.2 | Standing still, best-of-4 sample shown).
python compare_baseline.py <our_ckpt> <keys_all.tsv> <out_dir>"""
import json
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

ck_path, keys_path, out = ARGV[1], ARGV[2], ARGV[3]
BASE = osp.dirname(osp.abspath(keys_path))
dev = torch.device("cuda")
ck = torch.load(ck_path, map_location="cpu", weights_only=False)
a = ck["args"]
net = FrameFlowJoint(T=a["T"], width=a["width"], depth=a["depth"], heads=a["heads"]).to(dev).eval()
net.load_state_dict({k: v.float() for k, v in ck["net"].items()})
for k, v in a.items():
    setattr(tj.args, k, v)
W = tj.load_windows()
from halfsphere.backbone import SE2Backbone
from halfsphere.metrics import HalfLPIPS
bb = SE2Backbone.from_checkpoint(a["dec_job"], ckpt_fname=a["dec_ckpt"], dev_dir=a["dec_dev_dir"], device=dev, compute_dtype=torch.bfloat16)
bb.g.encoder = None
bb.g.decoder.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in torch.load(a["dec_state"], map_location="cpu", weights_only=False)["dec"].items()})
bb.g.requires_grad_(False).eval()
lp = HalfLPIPS(dev)
dec = lambda z: torch.cat([bb.decode(z[i:i + 17], 0.0) for i in range(0, z.shape[0], 17)]).float().clamp(-1, 1)
lat = tj.Lat()
T = a["T"]
keys = [l.rstrip("\n").split("\t") for l in open(keys_path) if l.strip()]
recs, panels = [], {}
with torch.no_grad():
    for ci, (split, vid, species, prompt) in enumerate(keys):
        w = next(x for x in W[split] if x["video_id"] == vid and x["f0"] == 0)
        z = tj.window_latents(lat, w).to(dev).float()
        real = load_window(vid, 0, range(T + 1), root=a["frames_dir"]).to(dev).float() / 127.5 - 1
        x0 = dec(z[:1])
        score = lambda x: float(lp.full(x, real[1:]).mean())
        ours = [torch.cat([x0, dec(net.sample(z[:1], steps=30, guidance=1.5, rho=a["rho"],
                                              generator=torch.Generator(device=dev).manual_seed(7000 + 97 * s + ci))[0])]) for s in range(4)]
        wan = [torch.from_numpy(np.load(osp.join(BASE, "out", f"{split}_{vid}_s{s}.npy"))).permute(0, 3, 1, 2).to(dev).float() / 127.5 - 1 for s in range(4)]
        Lo, Lw = [score(x[1:]) for x in ours], [score(x[1:]) for x in wan]
        fz = score(x0.expand(T, -1, -1, -1))
        r = {"split": split, "video_id": vid, "species": species, "prompt": prompt, "freeze": fz,
             "ours_1": Lo[0], "ours_best4": min(Lo), "wan_1": Lw[0], "wan_best4": min(Lw),
             "real_motion": float((real[1:] - real[:1]).abs().mean() / 2),
             "ours_motion": float((ours[0][1:] - ours[0][:1]).abs().mean() / 2), "wan_motion": float((wan[0][1:] - wan[0][:1]).abs().mean() / 2)}
        recs.append(r)
        panels.setdefault(split, []).append((species, torch.cat([real, ours[int(np.argmin(Lo))], wan[int(np.argmin(Lw))],
                                                                  x0.expand(T + 1, -1, -1, -1)], dim=3).cpu()))
        print(ci, split, vid, species, {k: round(v, 3) for k, v in r.items() if isinstance(v, float)}, flush=True)
os.makedirs(out, exist_ok=True)
summ = {}
for s in panels:
    R = [r for r in recs if r["split"] == s]
    summ[s] = {k: float(np.mean([r[k] for r in R])) for k in ("freeze", "ours_1", "ours_best4", "wan_1", "wan_best4", "real_motion", "ours_motion", "wan_motion")}
    summ[s]["ours_beats_freeze"] = int(sum(r["ours_best4"] < r["freeze"] for r in R))
    summ[s]["wan_beats_freeze"] = int(sum(r["wan_best4"] < r["freeze"] for r in R))
    summ[s]["ours_beats_wan"] = int(sum(r["ours_best4"] < r["wan_best4"] for r in R))
json.dump({"ckpt": ck_path, "summary": summ, "records": recs}, open(osp.join(out, "results.json"), "w"), indent=1)
print(json.dumps(summ, indent=1))
ff = "/fs/nexus-projects/brain_project/miniconda3/envs/sphere2/bin/ffmpeg"
font = "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans-Bold.ttf"
for s, P in panels.items():
    cols = [torch.cat([p for _, p in P[i::2]], dim=2) for i in range(2)]  # 2 clips across
    grid = torch.cat([cols[0], torch.ones_like(cols[0][..., :16]), cols[1]], dim=3)
    fr = ((grid.permute(0, 2, 3, 1).numpy() + 1) * 127.5).clip(0, 255).astype(np.uint8)
    h, w_ = fr.shape[1:3]
    hdr = ["Real", "Ours", "Wan2.2-5B", "Standing still"]
    txt = [f"drawtext=fontfile={font}:text='{t}':x={off + j * 256 + 10}:y=9:fontsize=18:fontcolor=black"
           for off in (0, 1024 + 16) for j, t in enumerate(hdr)]
    txt += [f"drawtext=fontfile={font}:text='{sp}':x={(i % 2) * 1040 + 8}:y={36 + (i // 2) * 256 + 8}:fontsize=16:fontcolor=white:box=1:boxcolor=black@0.5"
            for i, (sp, _) in enumerate(P)]
    vf = "pad=iw:ih+36:0:36:white," + ",".join(txt)
    subprocess.run([ff, "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w_}x{h}", "-r", "4", "-i", "-",
                    "-vf", vf, "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", osp.join(out, f"compare_{s}.mp4")], input=fr.tobytes(), check=True)
    print("wrote", osp.join(out, f"compare_{s}.mp4"))
