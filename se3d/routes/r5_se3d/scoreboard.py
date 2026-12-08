"""
SE3D scoreboard: sample N objects with a named method, then score them with ONE fixed protocol.

  realism      DINOv3 (frozen SE2 encoder) features of 4 views vs the nearest of 3,000 training objects; "realistic" =
               score >= 10th percentile of the 250 held-out test objects (same as sample.py)
  consistency  per-object 3DGS fit (gs_consistency.py): fit on 8 ring views, PSNR / LPIPS on the 4 held-out views
               (60/150/240/330 deg); fit on all 12 views, PSNR. mPSNR = PSNR over object pixels only (target or render
               not white, dilated 5 px), so small objects on a big white background get no free bonus.
  camera       canonical (elev 0, radius 1.735); seeds 5000.. (never used for any selection)

Method specs (comma-separated in --methods):
  cfg:A                      sampling config A of sample.CONFIGS (by letter)
  ang:85-60-60-60[:c]        explicit angles (first decode, then loop steps); :c = final clean decode at 0 deg
  cond:<w>:A                 caption-conditioned, guidance w (or w1-w2-.. per decode); prompts = captions of the n
                             held-out test objects (data.heldout_objects), item i <-> object i
  tie:<rho>:A                ablation: tied noise across view slots
  gs:A:R:ANG:final[:I]       ablation, 3D-aware sampling: cfg A, then R rounds of [fit 3DGS on the 12 views (I iters,
                             default 800) -> render -> SE3D encode -> turn ANG deg toward noise -> decode];
                             final = dec (last SE3D decode) or gs (last 3DGS render)
  gsc:<w>:A:R:ANG:final[:I]  ablation, the same with the caption and guidance w
  real                       the n real held-out test objects (reference row; same cameras and protocol)
  se2rec                     the same objects through the frozen SE2 encoder + decoder (floor of our image pipeline)
  from:<dir>                 rescore the samples.pt saved in <dir> (no new sampling)

Command lines:
    # best text-to-3D row: caption model + fine-tuned SE2 decoder, 200 prompts, 4 shards in parallel
    python -m se3d.routes.r5_se3d.scoreboard --methods cond:3:A --n 200 --ckpt se3d_clean_inj_ema_s60000.pt \
        --decoder_ckpt decoder_final_best.pt --dec_angle 20 --tag clean60k_newdec --out <dir> --shard 0 --nshard 4
    python -m se3d.routes.r5_se3d.merge_shards <dir>/clean60k_newdec__cond_3_A 4
    python -m se3d.routes.r5_se3d.scoreboard --methods real,se2rec --n 200 --out <dir>
Outputs per method in <out>/<tag>__<spec>: samples.pt (uint8 views), renders.pt, eval.json (per object + summary),
XX_strip.jpg and XX_orbit.mp4 for the first --videos objects.
"""
import argparse
import json
import math
import os
import os.path as osp
import random
import time

import numpy as np
import torch
import torch.nn.functional as F

from se3d.routes.r5_se3d.data import Objects, caption_embeddings, heldout_objects, load_views
from se3d.routes.r5_se3d.gs_consistency import CANON, K_, TE, TR, VIEWS, canon_cams, fit_views, orbit_video, render_views, save_rows
from se3d.routes.r5_se3d.model import load_se3d, sph
from se3d.routes.r5_se3d.sample import FV, config, fg_fraction, generate, realism_features

BANK = "/fs/nexus-scratch/vinayakg/se3d/results/r5_sphere3d/genlab/bank_3000.pt"  # cached realism bank + tau


def mpsnr(pred, gt):
    """Masked PSNR [B] of pred vs gt ([B, 3, H, W] in [0, 1]) over object pixels only: pixels where the target or the
    render is not white, dilated by 5 px."""
    fgm = F.max_pool2d(((pred.amin(1, keepdim=True) < 0.97) | (gt.amin(1, keepdim=True) < 0.97)).float(), 11, 1, 5)
    mse = ((pred - gt) ** 2 * fgm).sum((1, 2, 3)) / (3 * fgm.sum((1, 2, 3))).clamp_min(1)
    return -10 * torch.log10(mse.clamp_min(1e-10))


def shard_indices(n, shard, nshard):
    """Items of the n that this job does: shard, shard + nshard, ... (nshard = 1 -> all)."""
    return list(range(shard, n, nshard))


def method_name(spec, tag="", shard=0, nshard=1):
    """Output folder name of a method spec, e.g. ("cond:3:A", "clean60k") -> "clean60k__cond_3_A"."""
    name = (tag + "__" if tag else "") + (osp.basename(spec.split(":", 1)[1].rstrip("/")) + "_m" if spec.startswith("from:") else spec.replace(":", "_"))
    return name + (f"_sh{shard}of{nshard}" if nshard > 1 else "")


def main(argv=None):
    """Sample every method in --methods and score it with the same protocol (realism + 3DGS consistency); save samples and scores."""
    p = argparse.ArgumentParser(description="Sample + score SE3D methods with one fixed protocol (see the module docstring).")
    p.add_argument("--methods", required=True, help="comma-separated method specs")
    p.add_argument("--out", required=True)
    p.add_argument("--n", type=int, default=40, help="samples per method (= held-out prompts for cond)")
    p.add_argument("--seed0", type=int, default=5000)
    p.add_argument("--iters", type=int, default=2000, help="3DGS steps of the consistency test")
    p.add_argument("--videos", type=int, default=4)
    p.add_argument("--ckpt", default="/fs/nexus-scratch/vinayakg/se3d/ckpt/se3d_obj10k_step100000_ema.pt")
    p.add_argument("--split", default="/fs/nexus-scratch/vinayakg/se3d/data/r5_split_250.json")
    p.add_argument("--tag", default="", help="name prefix for this checkpoint in the outputs")
    p.add_argument("--cond", default="/fs/nexus-projects/genwildsplat/vinayakg/se3d/cond_clipL.npz", help="caption embeddings for cond / gsc")
    p.add_argument("--decoder_ckpt", default=None, help="fine-tuned SE2 decoder (se3d/train/ft_decoder_obj.py) for all decoding")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--nshard", type=int, default=1, help="> 1: this job does items shard, shard+nshard, ... of the n (merge with merge_shards.py)")
    p.add_argument("--dec_angle", type=float, default=0.0, help="SE2 decode angle (deg) for SE3D latents and se2rec")
    a = p.parse_args(argv)
    from se3d.eval.metrics import lpips, psnr
    from se3d.se2.wrapper import SE2

    os.makedirs(a.out, exist_ok=True)
    K = torch.tensor(K_, dtype=torch.float32, device="cuda")
    Wc = torch.tensor(canon_cams()[0], dtype=torch.float32, device="cuda")
    m, ck = load_se3d(a.ckpt)
    assert ck["views"] == VIEWS
    se2 = SE2("large-fdlite-256", decoder_ckpt=a.decoder_ckpt)
    dec = lambda zv: torch.cat([se2.to01(se2.decode(c, None, a.dec_angle)) for c in zv.split(12)]).clamp(0, 1)
    feat = lambda x01: realism_features(se2, x01)

    # realism bank + threshold tau, built once and cached (all jobs share it, so scores are comparable)
    if osp.exists(BANK):
        bk = torch.load(BANK, map_location="cuda"); bank, tau = bk["bank"], bk["tau"]
    else:  # build once, shared by all jobs
        S = json.load(open(a.split)); random.seed(1)
        bdirs = sorted(random.sample(S["train"], 3000))
        bank = torch.cat([feat(x.cuda()) for x in torch.utils.data.DataLoader(Objects(bdirs, [VIEWS[i] for i in FV]), batch_size=32, num_workers=4)])
        cal = []
        with torch.no_grad():
            for x in torch.utils.data.DataLoader(Objects(S["test"], [VIEWS[i] for i in FV]), batch_size=16, num_workers=4):
                x = x.cuda(); xs = dec(se2.encode(x.flatten(0, 1) * 2 - 1)).view_as(x)
                cal.append((feat(xs) @ bank.T).max(1).values)
        tau = float(np.percentile(torch.cat(cal).cpu().numpy(), 10))
        os.makedirs(osp.dirname(BANK), exist_ok=True)
        torch.save({"bank": bank, "tau": tau}, BANK + f".tmp{os.getpid()}"); os.replace(BANK + f".tmp{os.getpid()}", BANK)
    print(f"bank {tuple(bank.shape)} tau {tau:.4f}", flush=True)

    IDX = shard_indices(a.n, a.shard, a.nshard)
    seeds = [a.seed0 + i for i in IDX]

    def heldout_names():  # basenames of this job's held-out objects (the prompts of cond / gsc)
        """Object names of this job's share of the fixed held-out list (their captions are the prompts)."""
        names = [osp.basename(d) for d in heldout_objects(json.load(open(a.split))["test"], a.n)]
        return [names[i] for i in IDX]

    @torch.no_grad()
    def sample(spec, seeds):  # -> [len(seeds), 12, 3, 256, 256] in [0, 1]
        """Make the 12-view images of all seeds with one method spec -> [N, 12, 3, 256, 256] in [0, 1]."""
        kind, *r = spec.split(":")
        if kind == "from":
            return torch.load(osp.join(r[0], "samples.pt"))["x"].float().cuda() / 255
        if kind in ("real", "se2rec"):
            allo = heldout_objects(json.load(open(a.split))["test"], a.n)
            x = torch.stack([load_views(allo[i], VIEWS) for i in IDX]).cuda()
            return x if kind == "real" else torch.stack([dec(se2.encode(v * 2 - 1)) for v in x])
        if kind in ("cfg", "ang", "tie", "cond"):
            rho = float(r.pop(0)) if kind == "tie" else 0.0
            w = [float(v) for v in r.pop(0).split("-")] if kind == "cond" else 1.0
            w = w[0] if isinstance(w, list) and len(w) == 1 else w
            C = caption_embeddings(a.cond, heldout_names()).cuda() if kind == "cond" else None
            angles, clean = config(r[0]) if kind in ("cfg", "tie", "cond") else ([float(v) for v in r[0].split("-")], len(r) > 1 and r[1] == "c")
            out = torch.cat([generate(m, seeds[i:i + 8], angles, clean, 12, rho=rho, c=None if C is None else C[i:i + 8], w=w)
                             for i in range(0, len(seeds), 8)])
            return torch.stack([dec(o) for o in out])
        assert kind in ("gs", "gsc"), spec  # ablation: 3D-aware sampling loop
        w = float(r.pop(0)) if kind == "gsc" else 1.0
        Cc = caption_embeddings(a.cond, heldout_names()).cuda() if kind == "gsc" else None
        base, R, A, final = r[0], int(r[1]), float(r[2]), r[3]
        gi = int(r[4]) if len(r) > 4 else 800
        xs = []
        for i, s in enumerate(seeds):
            ci = None if Cc is None else Cc[i:i + 1]
            x = dec(generate(m, [s], *config(base), 12, c=ci, w=w)[0])
            g = torch.Generator(device="cuda").manual_seed(10_000 + s)
            for _ in range(R):
                with torch.enable_grad():
                    gsm, _ = fit_views(x, Wc, K, list(range(12)), gi)
                ren = render_views(gsm, Wc, K)
                zt = se2.encode(ren * 2 - 1).float()
                t = math.radians(A)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    zz = m.encode(zt[None]).float()
                    e = sph(torch.randn(zz.shape, device="cuda", generator=g))
                    zin, av = math.cos(t) * zz + math.sin(t) * e, torch.full((1,), A, device="cuda")
                    if ci is None or w == 1.0:
                        o = m.decode(zin, av, ci).float()[0]
                    else:  # classifier-free guidance, back on each view's sphere (as in generate)
                        dcd, dud = m.decode(zin, av, ci).float(), m.decode(zin, av, None).float()
                        gg = dud + w * (dcd - dud); o = sph(gg.flatten(0, 1)).view_as(gg)[0]
                x = dec(o)
            xs.append(ren if final == "gs" else x)
        return torch.stack(xs)

    # score every method with the same protocol: realism of 4 views, then 3DGS fits on 8 and on all 12 views
    for spec in a.methods.split(","):
        name = method_name(spec, a.tag, a.shard, a.nshard)
        od = osp.join(a.out, name); os.makedirs(od, exist_ok=True)
        t0 = time.time(); X = sample(spec, seeds); t_samp = (time.time() - t0) / len(seeds)
        if not spec.startswith("from:"):
            torch.save({"x": (X * 255).round().to(torch.uint8).cpu(), "seeds": seeds, "spec": spec, "ckpt": a.ckpt}, osp.join(od, "samples.pt"))
        R8, R12 = [], []
        with torch.no_grad():
            sims = (feat(X[:, FV]) @ bank.T).max(1).values.cpu().numpy()
        fg = fg_fraction(X).cpu().numpy()
        recs = []
        for k in range(len(seeds)):
            x = X[k]
            if fg[k] < 0.003:  # blank sample: a 3DGS fit would end with 0 Gaussians (gsplat crashes); score it as a failure
                recs.append({"seed": seeds[k], "sim": float(sims[k]), "fg": float(fg[k]), "realistic": False, "heldout_psnr": 0.0,
                             "heldout_lpips": 1.0, "full12_psnr": 0.0, "heldout_mpsnr": 0.0, "full12_mpsnr": 0.0, "blank": True})
                R8.append(torch.zeros(4, 3, 256, 256, dtype=torch.uint8)); R12.append(torch.zeros(12, 3, 256, 256, dtype=torch.uint8))
                continue
            # 3D consistency: fit on 8 views and test on the 4 held-out views; fit on all 12 to see how well one 3D object explains them
            g8, _ = fit_views(x, Wc, K, TR, a.iters)
            g12, _ = fit_views(x, Wc, K, list(range(12)), a.iters)
            with torch.no_grad():
                r8, r12 = render_views(g8, Wc, K), render_views(g12, Wc, K)
                rec = {"seed": seeds[k], "sim": float(sims[k]), "fg": float(fg[k]), "realistic": bool(sims[k] >= tau and fg[k] >= 0.02),
                       "heldout_psnr": psnr(r8[TE], x[TE]).mean().item(), "heldout_lpips": lpips(r8[TE], x[TE]).mean().item(),
                       "full12_psnr": psnr(r12, x).mean().item(), "heldout_mpsnr": mpsnr(r8[TE], x[TE]).mean().item(),
                       "full12_mpsnr": mpsnr(r12, x).mean().item()}
                R8.append((r8[TE] * 255).round().to(torch.uint8).cpu()); R12.append((r12 * 255).round().to(torch.uint8).cpu())
                if k < a.videos:
                    save_rows(osp.join(od, f"{k:02d}_strip.jpg"), (x, r8, r12))
                    orbit_video(osp.join(od, f"{k:02d}_orbit.mp4"), x, g12, K, CANON[0], CANON[1],
                                labels=("sample view (nearest)", "GS, ring height", "GS, 25 deg higher (unseen)"))
            recs.append(rec)
        torch.save({"r8_heldout": torch.stack(R8), "r12": torch.stack(R12), "TE": TE}, osp.join(od, "renders.pt"))
        keys = ["heldout_psnr", "heldout_lpips", "full12_psnr", "sim", "heldout_mpsnr", "full12_mpsnr", "fg"]
        summ = {q: float(np.mean([r[q] for r in recs])) for q in keys}
        summ.update({"pct_realistic": float(np.mean([r["realistic"] for r in recs]) * 100), "sec_per_sample": t_samp, "n": len(recs)})
        json.dump({"spec": spec, "ckpt": a.ckpt, "tau": tau, "summary": summ, "objects": recs}, open(osp.join(od, "eval.json"), "w"), indent=1)
        print("METHOD", name, json.dumps({q: round(v, 4) for q, v in summ.items()}), flush=True)
    print("GENLAB_DONE", a.out)


if __name__ == "__main__":
    main()
