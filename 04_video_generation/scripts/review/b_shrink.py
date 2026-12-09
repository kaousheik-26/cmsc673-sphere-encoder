"""Review B (latent only, no decoding): FrameNet-ensemble ghost on a handful of HorseRiding VAL windows (start 0, encoder z0).
Per horizon k: angle(z0, z^_k) for ensemble / seed-0 member / mean member vs real angle(z0, z_k); tangent shrinkage
||mean_m log_z0(z^m_k)|| / mean_m ||log_z0(z^m_k)||; point shrinkage ||mean_m z^m_k|| / sqrt(L) (before re-spherify);
per-token RMS spread (std over tokens) and |token channel mean| for real vs ensemble vs member."""
import argparse
import json
import math

import numpy as np
import torch

from halfsphere.geometry import f as spherify, bnorm
from spherevideo.baselines import geo_deg
from spherevideo.framenet import FrameNet
from spherevideo.predict import log_map
from spherevideo.ucf101 import LatentStore

p = argparse.ArgumentParser()
p.add_argument("--out", required=True)
p.add_argument("--clips", type=int, default=6)
args = p.parse_args()
T, dev = 32, torch.device("cuda")
SPECS = {"fnC_ens8": "workspace/runs/ff/fnC/results.json:fnC_ens8", "ucf_ens16": "workspace/runs/ucf_hr/eval_after_prune/results.json:mix1024_ens16"}


def paths(spec):
    fp, key = spec.split(":")
    return [q.strip() for q in json.load(open(fp))[key]["ckpt"].split(":", 1)[1].split(",")]


def load(pth, shape):  # as scripts/eval_frameflow.py FrameNetEns
    ck = torch.load(pth, map_location=dev, weights_only=False)
    a = ck["args"]
    n = FrameNet(token_dim=shape[-1], n_tokens=shape[-2], width=a["width"], depth=a["depth"], heads=a["heads"], arch=a["arch"]).to(dev).eval()
    n.load_state_dict({k: v.float() for k, v in ck["net"].items()})
    return n


def tokstat(z):  # [T,N,D] -> per-k (rms std over tokens, mean |channel mean|)
    r = z.square().mean(-1).sqrt()
    return r.std(1), z.mean(-1).abs().mean(1)


@torch.no_grad()
def main():
    st = LatentStore("workspace/ucf101_cache/fps8_imagenet256", ["HorseRiding"], "workspace/datasets/ucf101", device=dev)
    L = math.prod(st.latent_shape)
    rows = [r for r in st.views("val", False).tolist() if r[1] >= T + 1]
    rows = rows[:: max(1, len(rows) // 19)][:19][:: max(1, 19 // args.clips)][: args.clips]
    t = torch.arange(1, T + 1, device=dev).float() / T
    acc = {}

    def add(k, v):
        acc.setdefault(k, []).append(v.float().cpu().numpy())

    for name, spec in SPECS.items():
        P = paths(spec)
        nets = [load(q, st.latent_shape) for q in P]
        i0 = [i for i, q in enumerate(P) if "s0/" in q][0]
        for r in rows:
            z0 = st.Z[r[0]].float()[None]
            zz = z0.expand(T, *z0.shape[1:])
            zk = st.Z[r[0] + 1:r[0] + T + 1].float()
            mem = torch.stack([n(zz, t).float() for n in nets])
            en = spherify(mem.mean(0))
            logs = torch.stack([log_map(zz, m) for m in mem])
            add(f"{name}|angle_ens", geo_deg(zz, en))
            add(f"{name}|angle_s0", geo_deg(zz, mem[i0]))
            add(f"{name}|angle_member_mean", torch.stack([geo_deg(zz, m) for m in mem]).mean(0))
            add(f"{name}|tangent_shrink", bnorm(logs.mean(0)) / torch.stack([bnorm(l) for l in logs]).mean(0))
            add(f"{name}|point_norm_frac", bnorm(mem.mean(0)) / math.sqrt(L))
            add(f"{name}|member_spread_deg", torch.stack([geo_deg(m, en) for m in mem]).mean(0))
            add(f"{name}|err_ens", geo_deg(en, zk))
            add(f"{name}|err_s0", geo_deg(mem[i0], zk))
            a, b = tokstat(en); add(f"{name}|tok_rms_std_ens", a); add(f"{name}|tok_absmean_ens", b)
            a, b = tokstat(mem[i0]); add(f"{name}|tok_rms_std_s0", a); add(f"{name}|tok_absmean_s0", b)
            if name == "fnC_ens8":
                add("real|angle", geo_deg(zz, zk))
                a, b = tokstat(zk); add("real|tok_rms_std", a); add("real|tok_absmean", b)
        del nets
    out = {"clips": len(rows), "clip_rows": [int(r[0]) for r in rows], "per_k": {}, "mean": {}}
    for k, v in acc.items():
        m = np.stack(v).mean(0)
        out["per_k"][k] = [round(float(x), 4) for x in m]
        out["mean"][k] = float(m.mean())
    json.dump(out, open(args.out, "w"), indent=1)
    for k in out["mean"]:
        pk = out["per_k"][k]
        print(f"{k:32s} mean {out['mean'][k]:.4f}  k1 {pk[0]:.4f} k4 {pk[3]:.4f} k8 {pk[7]:.4f} k16 {pk[15]:.4f} k32 {pk[31]:.4f}", flush=True)


if __name__ == "__main__":
    main()
