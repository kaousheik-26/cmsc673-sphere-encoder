"""Sphere-trajectory view of FrameFlow rollouts vs the real latent paths (train and test clips).

For each clip (window start 0, frame 0 = the encoder latent, i.e. causal) we collect 33-frame latent paths:
  real (searched targets), real (encoder latents), FrameFlow samples, FrameNet-C ensemble (trained on searched targets).
All paths of one clip are embedded on a common 2-sphere: polar angle = the TRUE geodesic angle from frame 0
(so distances from the pole are exact), azimuth = direction within the top-2 principal directions of all the
clip's tangent vectors log_{z0}(z_k) pooled over every path. Writes JSON for the HTML page.
"""
import argparse
import json
import os.path as osp

import torch

from halfsphere.geometry import f as spherify
from spherevideo.baselines import geo_deg
from spherevideo.frameflow import FrameFlow
from spherevideo.framenet import FrameNet
from spherevideo.predict import log_map
from spherevideo.ucf101 import LatentStore, read_clip
from spherevideo.clips import write_mp4

p = argparse.ArgumentParser()
p.add_argument("--ff", default="workspace/runs/ff/final/K_c4_1k.pt")
p.add_argument("--cache", default="workspace/ucf101_cache/search_smooth")
p.add_argument("--enc_cache", default="workspace/ucf101_cache/fps8_imagenet256")
p.add_argument("--root", default="workspace/datasets/ucf101")
p.add_argument("--framenet", default="workspace/runs/ff/fnC/results.json")
p.add_argument("--framenet_key", default="fnC_ens8")
p.add_argument("--clips", type=int, default=8, help="clips per split")
p.add_argument("--samples", type=int, default=4)
p.add_argument("--guidance", type=float, default=1.0)
p.add_argument("--temp", type=float, default=1.0)
p.add_argument("--out", default="_setup/ucf/traj/traj.json")
p.add_argument("--classes", nargs="+", default=["HorseRiding"])
p.add_argument("--no_search", type=int, default=0, help="targets are encoder latents (no searched cache): drop the searched path and video")
p.add_argument("--prefix", default="", help="video file prefix, e.g. wan_")
p.add_argument("--pair_videos", default="_setup/ucf/traj/videos", help="write real / decoded-searched / generated mp4s per clip (empty = off)")
p.add_argument("--dec_job", default="sphere2-dinov3-vits16plus-pretrain-lvd1689m-base-imagenet-256px-ucf1")
p.add_argument("--dec_ckpt", default="ep0015.pth")
p.add_argument("--dec_dev_dir", default="workspace/decft")
args = p.parse_args()
T = 32


def load_ff(path, dev):
    ck = torch.load(path, map_location=dev, weights_only=False)
    a = ck["args"]
    ff = FrameFlow(ck["s_k"], patch=a["patch"], width=a["width"], depth=a["depth"], heads=a["heads"], noise_rho=a.get("noise_rho", 0.0), mode=a.get("model", "flow")).to(dev).eval()
    ff.load_state_dict({k: v.float() for k, v in ck["net"].items()})
    return ff


def load_fn(paths, shape, dev):
    nets = []
    for pth in paths:
        ck = torch.load(pth, map_location=dev, weights_only=False)
        a = ck["args"]
        n = FrameNet(token_dim=shape[-1], n_tokens=shape[-2], width=a["width"], depth=a["depth"], heads=a["heads"], arch=a["arch"]).to(dev).eval()
        n.load_state_dict({k: v.float() for k, v in ck["net"].items()})
        nets.append(n)
    return nets


def embed(z0, paths):
    """paths: dict name -> [33,N,D] (frame 0 included). Returns name -> [[x,y,z],...], captured variance."""
    V = {k: log_map(z0[None].expand_as(z), z).flatten(1).double() for k, z in paths.items()}
    A = torch.cat(list(V.values()))
    w, U = torch.linalg.eigh(A @ A.T)
    w = w.flip(0).clamp_min(0)
    # top-2 directions in latent space from the Gram eigenvectors
    Uv = U.flip(1)[:, :2]
    D = (A.T @ Uv)
    D = D / D.norm(dim=0, keepdim=True).clamp_min(1e-12)
    out = {}
    for k, v in V.items():
        th = torch.deg2rad(geo_deg(z0[None].expand_as(paths[k]).float(), paths[k].float())).double()
        c = v @ D
        d = c / c.norm(dim=1, keepdim=True).clamp_min(1e-12)
        d[0] = 0
        xyz = torch.stack([th.sin() * d[:, 0], th.sin() * d[:, 1], th.cos()], 1)
        out[k] = [[round(float(x), 4) for x in r] for r in xyz]
    return out, float(w[:2].sum() / w.sum().clamp_min(1e-12))


@torch.no_grad()
def main():
    dev = torch.device("cuda")
    S = LatentStore(args.cache, args.classes, args.root, device=dev)
    E = LatentStore(args.enc_cache, args.classes, args.root, device=dev)
    ff = load_ff(args.ff, dev)
    fn_paths = [q.strip() for q in json.load(open(args.framenet))[args.framenet_key]["ckpt"].split(":", 1)[1].split(",")]
    fns = load_fn(fn_paths, S.latent_shape, dev)
    if args.pair_videos:
        from halfsphere.backbone import SE2Backbone
        bb = SE2Backbone.from_checkpoint(args.dec_job, ckpt_fname=args.dec_ckpt or None, dev_dir=args.dec_dev_dir, device=dev, compute_dtype=torch.bfloat16)
        dec = lambda z: torch.cat([bb.decode(z[i:i + 33], 0.0) for i in range(0, z.shape[0], 33)]).float().clamp(-1, 1)
    res = {"ff": args.ff, "framenet": args.framenet_key, "guidance": args.guidance, "temp": args.temp, "clips": {}}
    for split in ("train", "test"):
        rows = [r for r in S.views(split, False).tolist() if r[1] >= T + 1]
        rows = rows[:: max(1, len(rows) // args.clips)][: args.clips]
        out = []
        for st, ln, _, cid, *_ in rows:
            z0 = E.Z[st].float()  # causal frame 0
            real_s = torch.cat([z0[None], S.Z[st + 1:st + T + 1].float()])
            real_e = E.Z[st:st + T + 1].float()
            paths = {"real (searched)": real_s, "real (encoder)": real_e}
            zz = z0[None].expand(T, *z0.shape)
            t = torch.arange(1, T + 1, device=dev).float() / T
            fnp = spherify(torch.stack([n(zz, t).float() for n in fns]).mean(0))
            paths["FrameNet-C"] = torch.cat([z0[None], fnp])
            for j in range(args.samples):
                g = torch.Generator(device=dev).manual_seed(900 + j)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    zh = ff.rollout(z0[None], T, steps=25, guidance=args.guidance, generator=g, temp=args.temp).float()[0]
                paths[f"FrameFlow #{j + 1}"] = torch.cat([z0[None], zh])
            zs0 = S.Z[st].float()  # searched frame 0 = the conditioning frame used in training (leaky)
            e_tr = []
            for j in range(args.samples):
                g = torch.Generator(device=dev).manual_seed(900 + j)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    zt = ff.rollout(zs0[None], T, steps=25, guidance=args.guidance, generator=g, temp=args.temp).float()[0]
                e_tr.append(float(geo_deg(zt, real_s[1:]).mean()))
            xyz, cap = embed(z0, paths)
            ang = {k: [round(float(a), 2) for a in geo_deg(z0[None].expand_as(z), z)] for k, z in paths.items()}
            err = {k: round(float(geo_deg(z[1:], real_s[1:]).mean()), 2) for k, z in paths.items() if k != "real (searched)"}
            step = {k: round(float(geo_deg(z[:-1], z[1:]).mean()), 2) for k, z in paths.items()}
            rec = {"clip": osp.basename(S.meta[cid]["rel"])[:-4], "xyz": xyz, "captured": round(cap, 3), "angle": ang, "err": err, "step": step}
            rec["err_ff_searched_z0"] = round(sum(e_tr) / len(e_tr), 2)
            if args.pair_videos:
                # trio view: real video (its encoder-latent path), decoded searched latents (searched path), FrameFlow sample 1
                trio = {"real video (encoder latents)": real_e, "searched latents": real_s, "generated (FrameFlow #1)": paths["FrameFlow #1"], "FrameNet": paths["FrameNet-C"]}
                if args.no_search:
                    trio.pop("searched latents")
                txyz, tcap = embed(z0, trio)
                name = rec["clip"]
                real = (read_clip(osp.join(args.root, "UCF-101", S.meta[cid]["rel"]), S.fps, bb.image_size, T + 1).float() / 127.5 - 1)
                write_mp4(real, osp.join(args.pair_videos, f"{args.prefix}{split}_{name}_real.mp4"), fps=S.fps)
                if not args.no_search:
                    write_mp4(dec(real_s).cpu(), osp.join(args.pair_videos, f"{args.prefix}{split}_{name}_searched.mp4"), fps=S.fps)
                write_mp4(dec(paths["FrameFlow #1"]).cpu(), osp.join(args.pair_videos, f"{args.prefix}{split}_{name}_gen.mp4"), fps=S.fps)
                write_mp4(dec(paths["FrameNet-C"]).cpu(), osp.join(args.pair_videos, f"{args.prefix}{split}_{name}_fn.mp4"), fps=S.fps)
                rec["trio"] = {"xyz": txyz, "captured": round(tcap, 3), "angle": {k: ang[{"real video (encoder latents)": "real (encoder)", "searched latents": "real (searched)", "generated (FrameFlow #1)": "FrameFlow #1", "FrameNet": "FrameNet-C"}[k]] for k in trio},
                               "videos": {"real": f"videos/{args.prefix}{split}_{name}_real.mp4", "searched": f"videos/{args.prefix}{split}_{name}_searched.mp4", "gen": f"videos/{args.prefix}{split}_{name}_gen.mp4", "fn": f"videos/{args.prefix}{split}_{name}_fn.mp4"},
                               "err_gen": err["FrameFlow #1"], "err_enc": err["real (encoder)"], "err_fn": err["FrameNet-C"]}
            out.append(rec)
            print(split, out[-1]["clip"], "captured", round(cap, 3), "err", err, flush=True)
        res["clips"][split] = out
    json.dump(res, open(args.out, "w"))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
