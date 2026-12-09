"""Deterministic VBench-style I2V metrics on decoded HorseRiding test rollouts (no LLMs; local weights only).

Methods: real video, decoded truth (searched latents), FrameNet (encoder-latent 16-seed ensemble, from encoder z0),
FrameFlow checkpoints (searched targets, causal encoder z0). Every rollout: frames 1..32 at 8 fps after frame 0.

Metrics (higher is better unless noted):
  i2v_subject   mean_t cos(DINOv3-CLS(frame_t), DINOv3-CLS(input image))            [VBench I2V-Subject; DINOv3 ViT-S/16+ instead of DINO ViT-B/16]
  subj_cons     mean_t 0.5*(cos(f_t, f_1) + cos(f_t, f_{t-1}))                        [VBench Subject consistency, DINOv3]
  ff_psnr/ssim/lpips  input image vs first generated frame (t=1)                       [first-frame fidelity; lpips lower is better]
  flicker_vb    (255 - mean|x_t - x_{t-1}|) / 255 on 0..255 pixels                    [VBench Temporal flickering formula]
  smooth_lin    1 - mean|x_t - (x_{t-1}+x_{t+1})/2| / 255                              [motion-smoothness PROXY: linear interpolation, not AMT]
Not computable here (weights not on the cluster, downloads off): FVD (I3D), CLIP-I / background consistency (CLIP),
I2V-Background (DreamSim), motion smoothness with AMT, dynamic degree with RAFT, camera RotErr/TransErr (not a camera-controlled task).
"""
import argparse
import json
import os
import os.path as osp

import numpy as np
import torch
import torch.nn.functional as Fn

from halfsphere.geometry import f as spherify
from spherevideo.frameflow import FrameFlow
from spherevideo.framenet import FrameNet
from spherevideo.ucf101 import LatentStore, read_clip

p = argparse.ArgumentParser()
p.add_argument("--ff", nargs="*", default=[], help="tag=path:guidance:temp")
p.add_argument("--refs", type=int, default=1, help="also score real, decoded truth and FrameNet")
p.add_argument("--cache", default="workspace/ucf101_cache/search_smooth")
p.add_argument("--enc_cache", default="workspace/ucf101_cache/fps8_imagenet256")
p.add_argument("--root", default="workspace/datasets/ucf101")
p.add_argument("--framenet", default="workspace/runs/ucf_hr/eval_after_prune/results.json")
p.add_argument("--framenet_key", default="mix1024_ens16")
p.add_argument("--samples", type=int, default=8)
p.add_argument("--clips", type=int, default=0, help="0 = all test clips with >= 33 frames")
p.add_argument("--dec_job", default="sphere2-dinov3-vits16plus-pretrain-lvd1689m-base-imagenet-256px-ucf1")
p.add_argument("--dec_ckpt", default="ep0015.pth")
p.add_argument("--dec_dev_dir", default="workspace/decft")
p.add_argument("--out", required=True)
args = p.parse_args()
T = 32


def ssim(a, b):  # a,b [F,3,H,W] in [0,1]; gaussian 11x11 sigma 1.5, mean over channels (Wang et al. 2004)
    g = torch.exp(-(torch.arange(11, device=a.device) - 5.0) ** 2 / (2 * 1.5 ** 2))
    w = (g[:, None] * g[None]) / g.sum() ** 2
    w = w.expand(3, 1, 11, 11)
    mu = lambda x: Fn.conv2d(x, w, groups=3)
    C1, C2 = 0.01 ** 2, 0.03 ** 2
    ma, mb = mu(a), mu(b)
    va, vb, cab = mu(a * a) - ma ** 2, mu(b * b) - mb ** 2, mu(a * b) - ma * mb
    s = ((2 * ma * mb + C1) * (2 * cab + C2)) / ((ma ** 2 + mb ** 2 + C1) * (va + vb + C2))
    return s.mean(dim=(1, 2, 3))


@torch.no_grad()
def main():
    dev = torch.device("cuda")
    from halfsphere.backbone import SE2Backbone
    from halfsphere.metrics import HalfLPIPS
    from transformers import AutoModel
    S = LatentStore(args.cache, ["HorseRiding"], args.root, device=dev)
    E = LatentStore(args.enc_cache, ["HorseRiding"], args.root, device=dev)
    bb = SE2Backbone.from_checkpoint(args.dec_job, ckpt_fname=args.dec_ckpt, dev_dir=args.dec_dev_dir, device=dev, compute_dtype=torch.bfloat16)
    lp = HalfLPIPS(dev)
    dino = AutoModel.from_pretrained("facebook/dinov3-vits16plus-pretrain-lvd1689m", local_files_only=True).to(dev).eval()
    mu_in = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    sd_in = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)

    def cls(x):  # [F,3,H,W] in [-1,1] -> unit DINOv3 CLS [F,384]
        x = Fn.interpolate((x + 1) / 2, size=224, mode="bicubic", align_corners=False).clamp(0, 1)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            d = dino(pixel_values=(x - mu_in) / sd_in).last_hidden_state[:, 0].float()
        return Fn.normalize(d, dim=-1)

    def dec(z):
        return torch.cat([bb.decode(z[i:i + 33], 0.0) for i in range(0, z.shape[0], 33)]).float().clamp(-1, 1)

    fns = []
    if args.refs:
        fn_paths = [q.strip() for q in json.load(open(args.framenet))[args.framenet_key]["ckpt"].split(":", 1)[1].split(",")]
        for pth in fn_paths:
            ck = torch.load(pth, map_location=dev, weights_only=False)
            a = ck["args"]
            n = FrameNet(token_dim=E.latent_shape[-1], n_tokens=E.latent_shape[-2], width=a["width"], depth=a["depth"], heads=a["heads"], arch=a["arch"]).to(dev).eval()
            n.load_state_dict({k: v.float() for k, v in ck["net"].items()})
            fns.append(n)
    ffs = {}
    for spec in args.ff:
        tag, rest = spec.split("=", 1)
        path, g, t = rest.rsplit(":", 2)
        ck = torch.load(path, map_location=dev, weights_only=False)
        a = ck["args"]
        m = FrameFlow(ck["s_k"], patch=a["patch"], width=a["width"], depth=a["depth"], heads=a["heads"], noise_rho=a.get("noise_rho", 0.0), mode=a.get("model", "flow")).to(dev).eval()
        m.load_state_dict({k: v.float() for k, v in ck["net"].items()})
        ffs[tag] = (m, float(g), float(t))

    rows = [r for r in S.views("test", False).tolist() if r[1] >= T + 1]
    if args.clips:
        rows = rows[:: max(1, len(rows) // args.clips)][: args.clips]
    acc = {}

    def score(name, x, inp):  # x [33,3,H,W] in [-1,1] (frame 0 = conditioning frame), inp = real frame 0
        gen = x[1:T + 1]
        f = cls(gen)
        f0 = cls(inp[None])
        u8 = ((x + 1) * 127.5)
        d1 = (u8[1:] - u8[:-1]).abs().mean()
        lin = (u8[1:-1] - 0.5 * (u8[:-2] + u8[2:])).abs().mean()
        a, b = (gen[:1] + 1) / 2, (inp[None] + 1) / 2
        mse = ((a - b) ** 2).mean()
        r = {"i2v_subject": float((f @ f0.T).mean()),
             "subj_cons": float(0.5 * ((f[1:] * f[:1]).sum(-1) + (f[1:] * f[:-1]).sum(-1)).mean()),
             "ff_psnr": float(10 * torch.log10(1 / mse.clamp_min(1e-10))), "ff_ssim": float(ssim(a, b)[0]),
             "ff_lpips": float(lp.full(gen[:1], inp[None])[0]),
             "flicker_vb": float((255 - d1) / 255), "smooth_lin": float(1 - lin / 255)}
        acc.setdefault(name, []).append(r)

    for ri, (st, ln, _, cid, *_) in enumerate(rows):
        rel = S.meta[cid]["rel"]
        real = (read_clip(osp.join(args.root, "UCF-101", rel), S.fps, bb.image_size, T + 1).float() / 127.5 - 1).to(dev)
        z0 = E.Z[st].float()
        if args.refs:
            score("real", real, real[0])
            score("decoded truth (searched)", dec(torch.cat([z0[None], S.Z[st + 1:st + T + 1].float()])), real[0])
            zz = z0[None].expand(T, *z0.shape)
            t = torch.arange(1, T + 1, device=dev).float() / T
            score("FrameNet ens16", dec(torch.cat([z0[None], spherify(torch.stack([n(zz, t).float() for n in fns]).mean(0))])), real[0])
        for tag, (m, g, tp) in ffs.items():
            for j in range(args.samples):
                gen = torch.Generator(device=dev).manual_seed(500 + j)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    zh = m.rollout(z0[None], T, steps=25, guidance=g, generator=gen, temp=tp).float()[0]
                score(tag, dec(torch.cat([z0[None], zh])), real[0])
        print(f"clip {ri + 1}/{len(rows)} {osp.basename(rel)}", flush=True)

    res = {"clips": len(rows), "samples": args.samples, "metrics": {}}
    for name, L in acc.items():
        res["metrics"][name] = {k: float(np.mean([r[k] for r in L])) for k in L[0]} | {"n": len(L)}
        print(f"{name:28s} " + " ".join(f"{k} {v:.4f}" for k, v in res["metrics"][name].items() if k != "n"), flush=True)
    os.makedirs(osp.dirname(args.out) or ".", exist_ok=True)
    json.dump(res, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
