"""Save overfit-experiment samples for the trajectory page: mp4s (real / decoded target / samples) + sphere-embedded paths.

save_viz(tag, z0 [N,256,384], zk [N,T,...], samples [list of [N,T,...]], bb, real [N,T,3,H,W] (frames 1..T), outdir)
writes <outdir>/videos/overfit_<tag>_{real,target,s0,s1}.mp4 (frame 0 prepended) and <outdir>/overfit_<tag>.json with,
per clip, the 2-sphere embedding of every path (polar angle = true geodesic angle from z0, azimuth = joint top-2 PCA
of the tangent vectors, as in scripts/ff_sphere_traj.py) and per-frame angles / errors.
"""
import json
import os
import os.path as osp

import torch

from spherevideo.baselines import geo_deg
from spherevideo.clips import write_mp4
from spherevideo.predict import log_map


def embed(z0, paths):
    V = {k: log_map(z0[None].expand_as(z), z).flatten(1).double() for k, z in paths.items()}
    A = torch.cat(list(V.values()))
    w, U = torch.linalg.eigh(A @ A.T)
    w = w.flip(0).clamp_min(0)
    D = A.T @ U.flip(1)[:, :2]
    D = D / D.norm(dim=0, keepdim=True).clamp_min(1e-12)
    out = {}
    for k, v in V.items():
        th = torch.deg2rad(geo_deg(z0[None].expand_as(paths[k]).float(), paths[k].float())).double()
        c = v @ D
        d = c / c.norm(dim=1, keepdim=True).clamp_min(1e-12)
        d[0] = 0
        out[k] = [[round(float(x), 4) for x in r] for r in torch.stack([th.sin() * d[:, 0], th.sin() * d[:, 1], th.cos()], 1)]
    return out, float(w[:2].sum() / w.sum().clamp_min(1e-12))


@torch.no_grad()
def save_viz(tag, z0, zk, samples, bb, real, outdir="_setup/ucf/traj", fps=8.0, meta=None):
    os.makedirs(osp.join(outdir, "videos"), exist_ok=True)
    dec = lambda z: torch.cat([bb.decode(z[i:i + 33].float(), 0.0) for i in range(0, z.shape[0], 33)]).float().clamp(-1, 1)
    rec = {"tag": tag, "meta": meta or {}, "clips": []}
    for n in range(z0.shape[0]):
        paths = {"target (encoder latents)": torch.cat([z0[n:n + 1], zk[n]])}
        for j, s in enumerate(samples[:2]):
            paths[f"sample {j + 1}"] = torch.cat([z0[n:n + 1], s[n]])
        xyz, cap = embed(z0[n].float(), {k: v.float() for k, v in paths.items()})
        x0 = dec(z0[n:n + 1])
        vids = {}
        realv = torch.cat([x0, real[n].float()])  # decoded frame 0 + real frames 1..T
        f = f"videos/overfit_{tag}_c{n}_real.mp4"; write_mp4(realv.cpu(), osp.join(outdir, f), fps=fps); vids["real"] = f
        f = f"videos/overfit_{tag}_c{n}_target.mp4"; write_mp4(dec(paths["target (encoder latents)"]).cpu(), osp.join(outdir, f), fps=fps); vids["target"] = f
        for j in range(len(samples[:2])):
            f = f"videos/overfit_{tag}_c{n}_s{j}.mp4"; write_mp4(dec(paths[f"sample {j + 1}"]).cpu(), osp.join(outdir, f), fps=fps); vids[f"s{j}"] = f
        ang = {k: [round(float(a), 2) for a in geo_deg(z0[n:n + 1].expand_as(v).float(), v.float())] for k, v in paths.items()}
        err = {k: [round(float(a), 2) for a in geo_deg(v[1:].float(), zk[n].float())] for k, v in paths.items() if k != "target (encoder latents)"}
        rec["clips"].append({"xyz": xyz, "captured": round(cap, 3), "angle": ang, "err": err, "videos": vids})
    json.dump(rec, open(osp.join(outdir, f"overfit_{tag}.json"), "w"))
    return rec
