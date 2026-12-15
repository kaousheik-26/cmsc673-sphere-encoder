"""Review A / tasks 2+3: latent-angle calibration, LPIPS-vs-angle, HorseRiding length stats and shot-cut check.

Angles are spherical geodesic angles (spherevideo.baselines.geo_deg) between whole 256x384 latents.
Pixel L1 = mean |dx| / 2 on [-1,1] frames (0..1 scale, same as eval_frameflow pix flicker). LPIPS = HalfLPIPS.full on REAL frames.
MAD = raw median absolute deviation (no 1.4826 factor).
"""
import argparse
import json
import os
import os.path as osp

import numpy as np
import torch

from spherevideo.baselines import geo_deg
from spherevideo.ucf101 import LatentStore, load_class_cache, parse_name, read_clip

p = argparse.ArgumentParser()
p.add_argument("--out", required=True)
p.add_argument("--cache", default="workspace/ucf101_cache/fps8_imagenet256")
p.add_argument("--srch_cache", default="workspace/ucf101_cache/search_smooth")
p.add_argument("--pre_cache", default="workspace/ucf101_cache/pre_fps8_g11-25_c2")
p.add_argument("--root", default="workspace/datasets/ucf101")
p.add_argument("--n_rand", type=int, default=20000, help="random pairs for (c), (d)")
p.add_argument("--n_lp", type=int, default=1500, help="LPIPS pairs per category")
p.add_argument("--pre_clips_per_class", type=int, default=3)
p.add_argument("--pre_frames", type=int, default=8)
p.add_argument("--k_mad", type=float, default=6.0)
args = p.parse_args()


def summ(x):
    x = np.asarray(x, dtype=np.float64)
    q = np.percentile(x, [5, 25, 50, 75, 95])
    return {"n": int(x.size), "mean": float(x.mean()), "p05": q[0], "q25": q[1], "median": q[2], "q75": q[3], "p95": q[4], "iqr": q[3] - q[1]}


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


@torch.no_grad()
def main():
    dev = torch.device("cuda")
    rng = np.random.default_rng(0)
    from halfsphere.metrics import HalfLPIPS
    lp = HalfLPIPS(dev)
    E = LatentStore(args.cache, ["HorseRiding"], args.root, device=dev)
    S = LatentStore(args.srch_cache, ["HorseRiding"], args.root, device=dev)
    assert torch.equal(E.rows, S.rows)
    v0 = E.views("train", False).tolist() + E.views("val", False).tolist() + E.views("test", False).tolist()
    rows_all = E.rows.tolist()
    flip_of = {(r[3]): r[0] for r in rows_all if r[4] == 1}  # clip id -> start of flipped view
    clips = []  # (start, length, cid, group, split)
    for r in v0:
        m = E.meta[r[3]]
        clips.append((r[0], r[1], r[3], parse_name(m["rel"])["group"], m["split"]))
    out = {}

    # ---------------------------------------------------------------- task 3a: lengths
    L = {}
    for sp in ("train", "val", "test", "all"):
        ln = np.array([c[1] for c in clips if sp == "all" or c[4] == sp])
        L[sp] = {"clips": int(ln.size), "median": float(np.median(ln)), "min": int(ln.min()), "max": int(ln.max()),
                 "mean": float(ln.mean()), "lt33": int((ln < 33).sum()), "ge33": int((ln >= 33).sum()),
                 "median_s": float(np.median(ln)) / E.fps}
    out["lengths_fps8"] = L
    print(json.dumps(L), flush=True)

    # ---------------------------------------------------------------- real frames (all HR clips, full length)
    real = {}
    mism = []
    for i, (st, ln, cid, g, sp) in enumerate(clips):
        x = read_clip(osp.join(args.root, "UCF-101", E.meta[cid]["rel"]), E.fps, 256)
        if x.shape[0] != ln:
            mism.append({"clip": E.meta[cid]["rel"], "cache_len": ln, "real_len": int(x.shape[0])})
        real[cid] = x[:ln]
    out["real_vs_cache_length_mismatch"] = mism
    print(f"read {len(real)} HR clips, {len(mism)} length mismatches", flush=True)

    def ang(Z, ia, ib, bs=512):
        ia, ib = torch.as_tensor(ia, device=dev), torch.as_tensor(ib, device=dev)
        return torch.cat([geo_deg(Z[ia[i:i + bs]], Z[ib[i:i + bs]]) for i in range(0, ia.numel(), bs)]).cpu().numpy()

    # ---------------------------------------------------------------- task 2: angle categories (global frame indices)
    pairs = {}  # name -> (ia, ib, meta list of (cid_a, fa, cid_b, fb)) for HR pairs
    for name, d in (("a_consec_1/8s", 1), ("b_1s", 8), ("b_2s", 16), ("b_4s", 32)):
        ia, ib, mt = [], [], []
        for st, ln, cid, g, sp in clips:
            for t in range(ln - d):
                ia.append(st + t); ib.append(st + t + d); mt.append((cid, t, cid, t + d))
        pairs[name] = (np.array(ia), np.array(ib), mt)
    ca = rng.integers(0, len(clips), 4 * args.n_rand)
    cb = rng.integers(0, len(clips), 4 * args.n_rand)
    ok = np.array([clips[a][3] != clips[b][3] for a, b in zip(ca, cb)])
    ca, cb = ca[ok][: args.n_rand], cb[ok][: args.n_rand]
    fa = np.array([rng.integers(0, clips[a][1]) for a in ca]); fb = np.array([rng.integers(0, clips[b][1]) for b in cb])
    pairs["c_HR_diff_clip_diff_group"] = (np.array([clips[a][0] for a in ca]) + fa, np.array([clips[b][0] for b in cb]) + fb,
                                          [(clips[a][2], int(x), clips[b][2], int(y)) for a, b, x, y in zip(ca, cb, fa, fb)])
    ang_res = {"encoder": {}, "searched": {}}
    A = {}
    for name, (ia, ib, mt) in pairs.items():
        A[name] = ang(E.Z, ia, ib)
        ang_res["encoder"][name] = summ(A[name])
        ang_res["searched"][name] = summ(ang(S.Z, ia, ib))
    # (e) flips: same frame, view 0 vs view 1
    ia = np.concatenate([np.arange(st, st + ln) for st, ln, cid, *_ in clips])
    ib = np.concatenate([np.arange(flip_of[cid], flip_of[cid] + ln) for st, ln, cid, *_ in clips])
    A["e_hflip"] = ang(E.Z, ia, ib)
    ang_res["encoder"]["e_hflip"] = summ(A["e_hflip"])
    ang_res["searched"]["e_hflip"] = summ(ang(S.Z, ia, ib))
    # (d) different UCF classes, pre corpus: sample clips per class, frames 0..pre_frames-1 (latents via memmap, no full load)
    pre_classes = sorted(os.listdir(args.pre_cache))
    pre_classes = [c for c in pre_classes if osp.isfile(osp.join(args.pre_cache, c, "index.json"))]
    PZ, Pmeta = [], []  # latent per sampled frame, (class idx, rel, frame)
    for ci, c in enumerate(pre_classes):
        mm, idx = load_class_cache(args.pre_cache, c)
        sel = rng.choice(len(idx["clips"]), size=min(args.pre_clips_per_class, len(idx["clips"])), replace=False)
        for k in sel:
            cl = idx["clips"][k]
            nf = min(args.pre_frames, cl["length"])
            PZ.append(torch.from_numpy(np.array(mm[cl["starts"][0]:cl["starts"][0] + nf], dtype=np.float16)))
            Pmeta += [(ci, cl["rel"], t) for t in range(nf)]
    PZ = torch.cat(PZ).to(dev)
    pc = np.array([m[0] for m in Pmeta])
    ia = rng.integers(0, len(Pmeta), 3 * args.n_rand); ib = rng.integers(0, len(Pmeta), 3 * args.n_rand)
    ok = pc[ia] != pc[ib]
    ia, ib = ia[ok][: args.n_rand], ib[ok][: args.n_rand]
    A["d_diff_class_pre"] = ang(PZ, ia, ib)
    ang_res["encoder"]["d_diff_class_pre"] = summ(A["d_diff_class_pre"])
    # same-class (pre), different clip, for reference
    clipid = np.array([hash(m[1]) for m in Pmeta])
    ja = rng.integers(0, len(Pmeta), 20 * args.n_rand); jb = rng.integers(0, len(Pmeta), 20 * args.n_rand)
    ok = (pc[ja] == pc[jb]) & (clipid[ja] != clipid[jb])
    ja, jb = ja[ok][: args.n_rand], jb[ok][: args.n_rand]
    ang_res["encoder"]["d_ref_same_class_diff_clip_pre"] = summ(ang(PZ, ja, jb))
    # HR frame vs other-class frame
    hr_idx = rng.integers(0, len(ib), 1)  # placeholder to keep rng state documented
    ha = pairs["c_HR_diff_clip_diff_group"][0][: args.n_rand]
    hb = rng.integers(0, len(Pmeta), ha.size)
    ang_res["encoder"]["d_HR_vs_other_class"] = summ(torch.cat([geo_deg(E.Z[torch.as_tensor(ha[i:i + 512], device=dev)], PZ[torch.as_tensor(hb[i:i + 512], device=dev)])
                                                                 for i in range(0, ha.size, 512)]).cpu().numpy())
    ang_res["pre_sample"] = {"classes": len(pre_classes), "frames": len(Pmeta), "clips_per_class": args.pre_clips_per_class, "frames_per_clip": args.pre_frames}
    out["angles_deg"] = ang_res
    for k, v in ang_res["encoder"].items():
        sv = ang_res["searched"].get(k)
        print(f"angle {k:34s} enc med {v['median']:.2f} IQR [{v['q25']:.2f},{v['q75']:.2f}]" + (f"  srch med {sv['median']:.2f} IQR [{sv['q25']:.2f},{sv['q75']:.2f}]" if sv else ""), flush=True)

    # ---------------------------------------------------------------- task 2b: LPIPS of REAL frame pairs vs encoder angle
    pre_real = {}
    need = {}
    sel_d = rng.choice(len(ia), size=min(args.n_lp, len(ia)), replace=False)
    for k in sel_d:
        for j in (ia[k], ib[k]):
            need.setdefault(Pmeta[j][1], set()).add(Pmeta[j][2])
    for rel in need:
        x = read_clip(osp.join(args.root, "UCF-101", rel), E.fps, 256, args.pre_frames)
        pre_real[rel] = x

    def lpips_l1(xa, xb, bs=64):
        lo, l1 = [], []
        for i in range(0, len(xa), bs):
            a = torch.stack(xa[i:i + bs]).to(dev).float() / 127.5 - 1
            b = torch.stack(xb[i:i + bs]).to(dev).float() / 127.5 - 1
            lo.append(lp.full(a, b).float().cpu()); l1.append(((a - b).abs().mean(dim=(1, 2, 3)) / 2).cpu())
        return torch.cat(lo).numpy(), torch.cat(l1).numpy()

    LP = {}
    lp_cats = [("a_consec_1/8s", args.n_lp), ("b_1s", args.n_lp // 3), ("b_2s", args.n_lp // 3), ("b_4s", args.n_lp // 3), ("c_HR_diff_clip_diff_group", args.n_lp)]
    for name, n in lp_cats:
        ia_, ib_, mt = pairs[name]
        s = rng.choice(len(mt), size=min(n, len(mt)), replace=False)
        xa = [real[mt[k][0]][mt[k][1]] for k in s]; xb = [real[mt[k][2]][mt[k][3]] for k in s]
        l, l1 = lpips_l1(xa, xb)
        LP[name] = (A[name][s], l, l1)
    xa, xb, keep = [], [], []
    for k in sel_d:
        ra, rb = Pmeta[ia[k]], Pmeta[ib[k]]
        if ra[2] < pre_real[ra[1]].shape[0] and rb[2] < pre_real[rb[1]].shape[0]:
            xa.append(pre_real[ra[1]][ra[2]]); xb.append(pre_real[rb[1]][rb[2]]); keep.append(k)
    l, l1 = lpips_l1(xa, xb)
    LP["d_diff_class_pre"] = (A["d_diff_class_pre"][np.array(keep)], l, l1)
    # flips: LPIPS(real, hflip(real)) vs flip angle
    s = rng.choice(len(A["e_hflip"]), size=min(args.n_lp // 2, len(A["e_hflip"])), replace=False)
    flat = [(cid, t) for st, ln, cid, *_ in clips for t in range(ln)]
    xa = [real[flat[k][0]][flat[k][1]] for k in s]; xb = [x.flip(-1) for x in xa]
    l, l1 = lpips_l1(xa, xb)
    LP["e_hflip"] = (A["e_hflip"][s], l, l1)

    edges = [0, 5, 10, 15, 20, 25, 30, 40, 50, 60, 70, 80, 90, 180]
    allang = np.concatenate([LP[k][0] for k in LP if k != "e_hflip"])
    alllp = np.concatenate([LP[k][1] for k in LP if k != "e_hflip"])
    alll1 = np.concatenate([LP[k][2] for k in LP if k != "e_hflip"])
    allcat = np.concatenate([[k] * len(LP[k][0]) for k in LP if k != "e_hflip"])
    bins = []
    for lo_, hi_ in zip(edges[:-1], edges[1:]):
        m = (allang >= lo_) & (allang < hi_)
        if m.sum() == 0:
            continue
        cats = {k: int((allcat[m] == k).sum()) for k in LP if k != "e_hflip" and (allcat[m] == k).sum()}
        bins.append({"angle_bin": [lo_, hi_], "n": int(m.sum()), "lpips_mean": float(alllp[m].mean()), "lpips_sd": float(alllp[m].std()),
                     "l1_mean": float(alll1[m].mean()), "mean_angle": float(allang[m].mean()), "categories": cats})
    per_cat = {k: {"n": len(v[0]), "angle_median": float(np.median(v[0])), "lpips_mean": float(v[1].mean()), "lpips_median": float(np.median(v[1])),
                   "l1_mean": float(v[2].mean()), "spearman_angle_lpips_within": spearman(v[0], v[1])} for k, v in LP.items()}
    out["lpips_vs_angle"] = {"note": "LPIPS / L1 between REAL frames of each pair; angle = encoder-latent geodesic angle; bins pool categories a-d (flips separate)",
                             "bins": bins, "per_category": per_cat, "spearman_pooled_a_to_d": spearman(allang, alllp)}
    for b in bins:
        print(f"bin {b['angle_bin']} n {b['n']} lpips {b['lpips_mean']:.3f} l1 {b['l1_mean']:.3f} {b['categories']}", flush=True)
    for k, v in per_cat.items():
        print(f"cat {k:30s} {v}", flush=True)

    # ---------------------------------------------------------------- task 3b: shot-cut check
    flagged, n_steps, n_flag = [], 0, 0
    per_clip_stats = []
    for st, ln, cid, g, sp in clips:
        x = real[cid]
        n = min(ln, x.shape[0])
        if n < 3:
            continue
        xf = x[:n].float() / 127.5 - 1
        l1 = ((xf[1:] - xf[:-1]).abs().mean(dim=(1, 2, 3)) / 2).numpy()
        a = ang(E.Z, np.arange(st, st + n - 1), np.arange(st + 1, st + n))
        a_s = ang(S.Z, np.arange(st, st + n - 1), np.arange(st + 1, st + n))
        th = {}
        for nm, v in (("l1", l1), ("angle", a)):
            med = np.median(v); mad = np.median(np.abs(v - med))
            th[nm] = (float(med), float(mad), float(med + args.k_mad * mad))
        fl = np.where((l1 > th["l1"][2]) | (a > th["angle"][2]))[0]
        n_steps += n - 1
        n_flag += len(fl)
        per_clip_stats.append({"clip": osp.basename(E.meta[cid]["rel"])[:-4], "split": sp, "len": int(n), "l1_med": th["l1"][0], "l1_mad": th["l1"][1],
                               "ang_med": th["angle"][0], "ang_mad": th["angle"][1], "l1_max": float(l1.max()), "ang_max": float(a.max())})
        if len(fl):
            flagged.append({"clip": osp.basename(E.meta[cid]["rel"])[:-4], "split": sp, "len": int(n),
                            "l1_median": th["l1"][0], "l1_mad": th["l1"][1], "l1_thresh": th["l1"][2],
                            "angle_median": th["angle"][0], "angle_mad": th["angle"][1], "angle_thresh": th["angle"][2],
                            "frames": [{"t": int(i + 1), "l1": float(l1[i]), "angle_enc": float(a[i]), "angle_srch": float(a_s[i]),
                                        "by": ("both" if (l1[i] > th["l1"][2] and a[i] > th["angle"][2]) else ("l1" if l1[i] > th["l1"][2] else "angle"))}
                                       for i in fl]})
    out["shot_cut"] = {"rule": f"step t-1->t flagged if real-pixel L1 or encoder step angle > median + {args.k_mad:g}*MAD (raw MAD) of that clip",
                       "clips": len(clips), "steps": n_steps, "flagged_steps": n_flag, "flagged_clips": len(flagged),
                       "flagged_both_steps": sum(1 for c in flagged for fr in c["frames"] if fr["by"] == "both"),
                       "flagged": flagged, "per_clip": per_clip_stats}
    print(f"shot-cut: {len(flagged)} clips flagged, {n_flag}/{n_steps} steps", flush=True)
    for c in flagged:
        print(c["clip"], c["split"], c["len"], [(f["t"], round(f["l1"], 3), round(f["angle_enc"], 1), f["by"]) for f in c["frames"]], flush=True)
    json.dump(out, open(args.out, "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
