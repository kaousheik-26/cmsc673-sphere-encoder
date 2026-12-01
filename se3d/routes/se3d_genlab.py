"""
SE3D generation lab: sample N objects with a named method, then score them with ONE fixed protocol:
  realism      DINOv3 (frozen SE2 encoder) features of 4 views vs the nearest of 3,000 training objects; "realistic" =
               score >= 10th percentile of the 250 held-out test objects (same as se3d_gen_select.py)
  consistency  per-object 3DGS fit (se3d/gs/fit_gsplat.py, visual-hull init, sh0): fit on 8 ring views, PSNR / LPIPS on the
               4 held-out views (60/150/240/330 deg); fit on all 12 views, PSNR (same as se3d_gs_consistency.py)
  standard camera (elev 0, radius 1.735), seeds 5000.. (never used for selection)
Method specs (comma-separated in --methods):
  cfg:E                      a sampling setting of se3d_gen_select.CONFIGS (by letter)
  ang:85-60-60-60[:c]        explicit angles (first decode, then loop steps); :c = final clean decode at 0 deg
  gs:E:R:A:final[:I]         3D-aware sampling: start with cfg E, then R rounds of [fit GS on the 12 views (I iters,
                             default 800) -> render the 12 views -> SE3D encode -> turn A deg toward noise -> decode];
                             final = dec (last SE3D decode) or gs (last GS render)
  real                       40 real held-out test objects (reference row; same cameras and protocol)
  from:<dir>                 rescore the samples.pt saved in <dir> (no new sampling)
Masked PSNR (mpsnr) = PSNR over object pixels only (target or render not white, dilated 5 px), so small objects on a big
white background do not get a free bonus.
  python -m se3d.routes.se3d_genlab --methods cfg:A,cfg:E,gs:E:2:30:dec --n 40 --out <dir> [--ckpt ...]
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
from PIL import Image

from se3d.eval.gs_video import visual_hull_points, write_panels
from se3d.eval.metrics import lpips, psnr
from se3d.geometry.cameras import orbit_w2c
from se3d.gs.fit_gsplat import fit_gs, render_gs
from se3d.routes.r5_sphere3d import Objects, Sphere3D, sph
from se3d.routes.se3d_gen_select import CONFIGS, FV, generate
from se3d.routes.se3d_gs_consistency import CANON, K_, TE, TR, VIEWS, canon_cams

BANK = "/fs/nexus-scratch/vinayakg/se3d/results/r5_sphere3d/genlab/bank_3000.pt"


def cfg(letter):
    return CONFIGS[next(k for k in CONFIGS if k.startswith(letter + " "))]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--methods", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--n", type=int, default=40)
    p.add_argument("--seed0", type=int, default=5000)
    p.add_argument("--iters", type=int, default=2000, help="GS iters of the consistency test")
    p.add_argument("--videos", type=int, default=4)
    p.add_argument("--ckpt", default="/fs/nexus-scratch/vinayakg/se3d/ckpt/se3d_obj10k_step100000_ema.pt")
    p.add_argument("--split", default="/fs/nexus-scratch/vinayakg/se3d/data/r5_split_250.json")
    p.add_argument("--tag", default="", help="name prefix for this checkpoint in the outputs")
    p.add_argument("--cond", default="/fs/nexus-projects/genwildsplat/vinayakg/se3d/cond_clipL.npz", help="text embeddings for cond:<w>:<cfg> (prompts = captions of the 'real' row's test objects)")
    p.add_argument("--decoder_ckpt", default=None, help="fine-tuned SE2 decoder (se3d/train/ft_decoder_obj.py) for all decoding")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--nshard", type=int, default=1, help="> 1: this job does items shard, shard+nshard, ... of the n (prompts/seeds from the full n)")
    p.add_argument("--dec_angle", type=float, default=0.0, help="SE2 decode angle (deg) for SE3D latents and se2rec")
    a = p.parse_args()
    from se3d.se2.wrapper import SE2

    os.makedirs(a.out, exist_ok=True)
    K = torch.tensor(K_, dtype=torch.float32, device="cuda")
    Wc = torch.tensor(canon_cams()[0], dtype=torch.float32, device="cuda")
    ck = torch.load(a.ckpt, map_location="cuda", weights_only=False)
    assert ck["views"] == VIEWS
    from se3d.routes.r5_sphere3d import load_se3d
    m, _ = load_se3d(a.ckpt)
    se2 = SE2("large-fdlite-256", decoder_ckpt=a.decoder_ckpt)
    dec = lambda zv: torch.cat([se2.to01(se2.decode(c, None, a.dec_angle)) for c in zv.split(12)]).clamp(0, 1)

    @torch.no_grad()
    def feat(x01):  # [N,V,3,H,W] -> [N,384]
        N, V = x01.shape[:2]
        t = torch.cat([se2.encode_tokens(c * 2 - 1).mean(1) for c in x01.flatten(0, 1).split(48)])
        return F.normalize(F.normalize(t, dim=1).view(N, V, -1).mean(1), dim=1)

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

    def gsfit(x, idx, iters):  # x [12,3,H,W] -> GS fitted on views idx
        xh = x[idx].permute(0, 2, 3, 1).contiguous()
        xyz, col = visual_hull_points(xh, Wc[idx], K)
        if xyz.shape[0] < 500:
            xyz = (torch.rand(20000, 3, device="cuda") * 2 - 1) * 0.45; col = torch.full_like(xyz, 0.5)
        return fit_gs(xh, Wc[idx], K, xyz, col, iters=iters, sh_degree=0)

    def render(g, W):
        return torch.cat([render_gs(g, W[i:i + 12], K, 256, 256)[0] for i in range(0, len(W), 12)]).permute(0, 3, 1, 2).clamp(0, 1)

    def mpsnr(pred, gt):  # [B,3,H,W] in [0,1]; PSNR over object pixels (target or render not white, dilated)
        fgm = F.max_pool2d(((pred.amin(1, keepdim=True) < 0.97) | (gt.amin(1, keepdim=True) < 0.97)).float(), 11, 1, 5)
        mse = ((pred - gt) ** 2 * fgm).sum((1, 2, 3)) / (3 * fgm.sum((1, 2, 3))).clamp_min(1)
        return -10 * torch.log10(mse.clamp_min(1e-10))

    @torch.no_grad()
    def sample(spec, seeds):
        kind, *r = spec.split(":")
        if kind == "from":
            return torch.load(osp.join(r[0], "samples.pt"))["x"].float().cuda() / 255
        if kind in ("real", "se2rec"):  # se2rec: real views through the frozen SE2 encoder + decoder (floor of our pipeline)
            S = json.load(open(a.split)); random.seed(0)
            from se3d.routes.r5_sphere3d import load_views
            allo = sorted(random.sample(S["test"], a.n))  # draw ONCE (inside the comprehension it re-drew per item)
            x = torch.stack([load_views(allo[i], VIEWS) for i in IDX]).cuda()
            return x if kind == "real" else torch.stack([dec(se2.encode(v * 2 - 1)) for v in x])
        if kind in ("cfg", "ang", "tie", "cond"):
            rho = float(r.pop(0)) if kind == "tie" else 0.0  # tie:<rho>:<cfg letter>
            w = [float(v) for v in r.pop(0).split("-")] if kind == "cond" else 1.0  # cond:<w or w1-w2-..per step>:<cfg letter>
            w = w[0] if isinstance(w, list) and len(w) == 1 else w
            C = None
            if kind == "cond":
                S = json.load(open(a.split)); random.seed(0)
                cz = np.load(a.cond); row = {n: i for i, n in enumerate(cz["names"])}
                names = [osp.basename(d) for d in sorted(random.sample(S["test"], a.n))]; names = [names[i] for i in IDX]
                C = torch.from_numpy(cz["emb"][[row[n] for n in names]]).float().cuda()
            angles, clean = cfg(r[0]) if kind in ("cfg", "tie", "cond") else ([float(v) for v in r[0].split("-")], len(r) > 1 and r[1] == "c")
            out = torch.cat([generate(m, seeds[i:i + 8], angles, clean, 12, rho=rho, c=None if C is None else C[i:i + 8], w=w)
                             for i in range(0, len(seeds), 8)])
            return torch.stack([dec(o) for o in out])
        assert kind in ("gs", "gsc"), spec  # gsc:<guidance w>:<base cfg>:<rounds>:<angle>:<final x|gs>[:<gs iters>] = gs + caption
        w = float(r.pop(0)) if kind == "gsc" else 1.0
        Cc = None
        if kind == "gsc":
            S = json.load(open(a.split)); random.seed(0)
            cz = np.load(a.cond); row = {n: i for i, n in enumerate(cz["names"])}
            names = [osp.basename(d) for d in sorted(random.sample(S["test"], a.n))]; names = [names[i] for i in IDX]
            Cc = torch.from_numpy(cz["emb"][[row[n] for n in names]]).float().cuda()
        base, R, A, final = r[0], int(r[1]), float(r[2]), r[3]
        gi = int(r[4]) if len(r) > 4 else 800
        xs = []
        for i, s in enumerate(seeds):
            ci = None if Cc is None else Cc[i:i + 1]
            x = dec(generate(m, [s], *cfg(base), 12, c=ci, w=w)[0])
            g = torch.Generator(device="cuda").manual_seed(10_000 + s)
            for _ in range(R):
                with torch.enable_grad():
                    gsm = gsfit(x, list(range(12)), gi)
                ren = render(gsm, Wc)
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

    IDX = list(range(a.shard, a.n, a.nshard))  # nshard 1 -> all n items, unchanged behaviour
    seeds = [list(range(a.seed0, a.seed0 + a.n))[i] for i in IDX]
    summary = {}
    for spec in a.methods.split(","):
        name = (a.tag + "__" if a.tag else "") + (osp.basename(spec.split(":", 1)[1].rstrip("/")) + "_m" if spec.startswith("from:") else spec.replace(":", "_"))
        name += f"_sh{a.shard}of{a.nshard}" if a.nshard > 1 else ""
        od = osp.join(a.out, name); os.makedirs(od, exist_ok=True)
        t0 = time.time(); X = sample(spec, seeds); t_samp = (time.time() - t0) / len(seeds)
        if not spec.startswith("from:"):
            torch.save({"x": (X * 255).round().to(torch.uint8).cpu(), "seeds": seeds, "spec": spec, "ckpt": a.ckpt}, osp.join(od, "samples.pt"))
        R8, R12 = [], []
        with torch.no_grad():
            sims = (feat(X[:, FV]) @ bank.T).max(1).values.cpu().numpy()
        fg = (X.amin(2) < 0.97).float().mean((1, 2, 3)).cpu().numpy()
        recs = []
        for k in range(len(seeds)):
            x = X[k]
            if fg[k] < 0.003:  # blank sample: a GS fit would end with 0 Gaussians (gsplat crashes); score it as a failure
                recs.append({"seed": seeds[k], "sim": float(sims[k]), "fg": float(fg[k]), "realistic": False, "heldout_psnr": 0.0,
                             "heldout_lpips": 1.0, "full12_psnr": 0.0, "heldout_mpsnr": 0.0, "full12_mpsnr": 0.0, "blank": True})
                R8.append(torch.zeros(4, 3, 256, 256, dtype=torch.uint8)); R12.append(torch.zeros(12, 3, 256, 256, dtype=torch.uint8))
                continue
            g8 = gsfit(x, TR, a.iters); g12 = gsfit(x, list(range(12)), a.iters)
            with torch.no_grad():
                r8, r12 = render(g8, Wc), render(g12, Wc)
                rec = {"seed": seeds[k], "sim": float(sims[k]), "fg": float(fg[k]), "realistic": bool(sims[k] >= tau and fg[k] >= 0.02),
                       "heldout_psnr": psnr(r8[TE], x[TE]).mean().item(), "heldout_lpips": lpips(r8[TE], x[TE]).mean().item(),
                       "full12_psnr": psnr(r12, x).mean().item(), "heldout_mpsnr": mpsnr(r8[TE], x[TE]).mean().item(),
                       "full12_mpsnr": mpsnr(r12, x).mean().item()}
                R8.append((r8[TE] * 255).round().to(torch.uint8).cpu()); R12.append((r12 * 255).round().to(torch.uint8).cpu())
                if k < a.videos:
                    rows = torch.cat([torch.cat(list(t), 2) for t in (x, r8, r12)], 1)
                    Image.fromarray((rows.permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)).save(osp.join(od, f"{k:02d}_strip.jpg"), quality=88)
                    azs = np.arange(0, 360, 7.5)
                    ring = render(g12, torch.tensor(np.stack([orbit_w2c(z, CANON[0], CANON[1]) for z in azs]), dtype=torch.float32, device="cuda"))
                    high = render(g12, torch.tensor(np.stack([orbit_w2c(z, CANON[0] + 25, CANON[1]) for z in azs]), dtype=torch.float32, device="cuda"))
                    write_panels(osp.join(od, f"{k:02d}_orbit.mp4"), [("sample view (nearest)", x[[int(round(z / 30)) % 12 for z in azs]]),
                                                                    ("GS, ring height", ring), ("GS, 25 deg higher (unseen)", high)], fps=12)
            recs.append(rec)
        torch.save({"r8_heldout": torch.stack(R8), "r12": torch.stack(R12), "TE": TE}, osp.join(od, "renders.pt"))
        keys = ["heldout_psnr", "heldout_lpips", "full12_psnr", "sim", "heldout_mpsnr", "full12_mpsnr", "fg"]
        summ = {q: float(np.mean([r[q] for r in recs])) for q in keys}
        summ.update({"pct_realistic": float(np.mean([r["realistic"] for r in recs]) * 100), "sec_per_sample": t_samp, "n": len(recs)})
        json.dump({"spec": spec, "ckpt": a.ckpt, "tau": tau, "summary": summ, "objects": recs}, open(osp.join(od, "eval.json"), "w"), indent=1)
        summary[name] = summ
        print("METHOD", name, json.dumps({q: round(v, 4) for q, v in summ.items()}), flush=True)
    print("GENLAB_DONE", a.out)


if __name__ == "__main__":
    main()
