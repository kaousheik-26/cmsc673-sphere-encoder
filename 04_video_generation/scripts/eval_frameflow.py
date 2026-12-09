"""Held-out evaluation of FrameFlow vs FrameNet (16-seed ensemble), freeze and the decoded truth on UCF-101 HorseRiding.

Windows: every 1 s of each clip (start 0 included), horizon k = 1..32 at 8 fps; short windows score their valid k only.
Metrics (per horizon, then averaged over k, matching the FrameNet numbers):
  single     geodesic error of one sample (mean over the n samples)        bo{n}   clip-level best of n samples
  move       angle(z0, z^_k)  vs real angle(z0, z_k)                       flicker angle(z^_{k-1}, z^_k) vs real
  fd         latent Frechet distance (FVD proxy): per-window trajectory of token-mean latents (32 x 384) -> PCA(32)
             fit on train real windows; generated vs real test windows (full-length windows only)
  pix_flicker  mean |x_k - x_{k-1}| of decoded frames (0..1 scale) on rendered windows, vs decoded truth
  python 04_video_generation/scripts/eval_frameflow.py --ff run/ckpt/top/step_X.pt --tag ff --out workspace/runs/ff/eval_test --splits test
"""
import argparse
import json
import os
import os.path as osp

import numpy as np
import torch

from halfsphere.geometry import f as spherify
from spherevideo.baselines import geo_deg
from spherevideo.clips import write_mp4
from spherevideo.framenet import FrameNet
from spherevideo.frameflow import FrameFlow
from spherevideo.ucf101 import LatentStore, read_clip

p = argparse.ArgumentParser()
p.add_argument("--ff", nargs="+", required=True, help="FrameFlow checkpoints")
p.add_argument("--tags", nargs="+", default=None)
p.add_argument("--out", required=True)
p.add_argument("--cache", default="workspace/ucf101_cache/fps8_imagenet256")
p.add_argument("--root", default="workspace/datasets/ucf101")
p.add_argument("--classes", nargs="+", default=["HorseRiding"])
p.add_argument("--splits", nargs="*", default=["val"])
p.add_argument("--bs", type=int, default=16, help="eval windows per batch")
p.add_argument("--max_windows", type=int, default=0, help="evenly spaced subset of windows (0 = all)")
p.add_argument("--no_framenet", type=int, default=0, help="skip FrameNet (e.g. when the cache is not encoder latents)")
p.add_argument("--fn_cache", default="", help="encoder-latent cache with the same row layout: decoded FrameNet rollouts start from its latents")
p.add_argument("--n", type=int, default=8)
p.add_argument("--steps", type=int, default=25)
p.add_argument("--method", default="euler", choices=["euler", "heun"])
p.add_argument("--sigma", type=float, nargs="+", default=[0.0])
p.add_argument("--guidance", type=float, nargs="+", default=[1.0])
p.add_argument("--temp", type=float, nargs="+", default=[1.0], help="initial-noise temperature (<1 trades diversity for accuracy)")
p.add_argument("--configs", nargs="*", default=[], help="explicit guidance:temp pairs, e.g. 1.25:0.7 1:1 (overrides the --guidance x --temp grid)")
p.add_argument("--framenet", default="workspace/runs/ucf_hr/eval_after_prune/results.json", help="results.json naming the ensemble ckpts")
p.add_argument("--framenet_key", default="mix1024_ens16")
p.add_argument("--videos", type=int, default=0, help="test clips to render + decoded flicker")
p.add_argument("--video_samples", type=int, default=3)
p.add_argument("--pix_clips", type=int, default=0, help="clips for decoded metrics (LPIPS vs real, pixel flicker)")
p.add_argument("--pix_samples", type=int, default=4)
p.add_argument("--pix_split", default="test")
p.add_argument("--dec_variants", nargs="+", default=["p0a0"], help="p<proj 0|1>a<decoder angle deg>")
p.add_argument("--video_variant", default="")
p.add_argument("--dec_job", default="", help="decoder experiment dir (default = --job_dir)")
p.add_argument("--dec_ckpt", default="")
p.add_argument("--dec_dev_dir", default="")
p.add_argument("--dev_dir", default="workspace")
p.add_argument("--job_dir", default="sphere2-base-imagenet-256px")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--z0_cache", default="", help="cache (same row layout) whose latents are used as the CONDITIONING frame z0, e.g. encoder latents: causal z0 for searched-target models")
p.add_argument("--feat_fd", type=int, default=0, help="also compute Frechet distances on decoded frames (FID-style): DINOv3 CLS, VGG16 pool5, DINOv3 temporal deltas")
p.add_argument("--seed_per_window", type=int, default=0, help="1: every (window, sample j) gets its own noise seed (from the window's start frame), independent of "
               "batch size / composition; decoded clips are seeded the same way from their start frame (= latent window at start 0)")
args = p.parse_args()
T = 32


def PAIRS():
    if args.configs:
        return [tuple(float(x) for x in c.split(":")) for c in args.configs]
    return [(a, b) for a in args.guidance for b in args.temp]


def win_seed(start, j, split):
    """--seed_per_window: seed of sample j for the window starting at global frame `start` (distinct per (start, j, split))."""
    return args.seed * (1 << 40) + int(start) * 1009 + j * 7 + (0 if split == "test" else 1)


def load_ff(path, dev):
    ck = torch.load(path, map_location=dev, weights_only=False)
    a = ck["args"]
    ff = FrameFlow(ck["s_k"], patch=a["patch"], width=a["width"], depth=a["depth"], heads=a["heads"], noise_rho=a.get("noise_rho", 0.0), mode=a.get("model", "flow")).to(dev).eval()
    ff.load_state_dict({k: v.float() for k, v in ck["net"].items()})
    return ff


class FrameNetEns(torch.nn.Module):
    def __init__(self, paths, store, dev):
        super().__init__()
        nets = []
        for pth in paths:
            ck = torch.load(pth, map_location=dev, weights_only=False)
            a = ck["args"]
            n = FrameNet(token_dim=store.latent_shape[-1], n_tokens=store.latent_shape[-2], width=a["width"], depth=a["depth"],
                         heads=a["heads"], arch=a["arch"]).to(dev).eval()
            n.load_state_dict({k: v.float() for k, v in ck["net"].items()})
            nets.append(n)
        self.nets = torch.nn.ModuleList(nets)

    def clip(self, z0):  # [B,N,D] -> [B,T,N,D]
        B = z0.shape[0]
        zz = z0[:, None].expand(B, T, *z0.shape[1:]).reshape(B * T, *z0.shape[1:])
        t = (torch.arange(1, T + 1, device=z0.device).float() / T).repeat(B)
        out = spherify(torch.stack([n(zz, t).float() for n in self.nets]).mean(0))
        return out.view(B, T, *z0.shape[1:])


def windows(store, split):
    W = store.eval_windows(split, T, 1.0)
    return W[:: max(1, len(W) // args.max_windows)][: args.max_windows] if args.max_windows and split != "train" else W


Z0 = None


def gather(store, W):
    w = torch.tensor([x[:2] for x in W], device=store.device)
    s, km = w[:, 0], w[:, 1]
    ar = torch.arange(1, T + 1, device=store.device)
    B = s.shape[0]
    zk = store.Z[(s[:, None] + ar[None].clamp(max=km[:, None])).flatten()].float().view(B, T, *store.latent_shape)
    return (Z0 if Z0 is not None else store.Z)[s].float(), zk, ar[None] <= km[:, None]


def traj_feat(z):  # [B,T,N,D] -> [B, T*D]
    return z.float().mean(2).flatten(1)


def frechet(a, b):
    from scipy import linalg
    mu1, mu2 = a.mean(0), b.mean(0)
    s1, s2 = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    cs, _ = linalg.sqrtm(s1 @ s2, disp=False)
    return float(((mu1 - mu2) ** 2).sum() + np.trace(s1 + s2 - 2 * cs.real))


@torch.no_grad()
def score(gen_fn, store, W, n, pca):
    """gen_fn(z0, j, windows) -> [B,T,N,D] sample j of these windows. Returns per-k metrics + FD."""
    acc = torch.zeros(7, T, dtype=torch.float64, device=store.device)
    feats_gen, feats_real = [], []
    for i in range(0, len(W), args.bs):
        z0, zk, mask = gather(store, W[i:i + args.bs])
        B = z0.shape[0]
        m = mask.float()
        E, single = [], torch.zeros(B, T, device=store.device)
        for j in range(n):
            zh = gen_fn(z0, j, W[i:i + args.bs])
            e = geo_deg(zh.flatten(0, 1), zk.flatten(0, 1)).view(B, T)
            E.append(e)
            single += e / n
            mv = geo_deg(z0[:, None].expand_as(zh).flatten(0, 1), zh.flatten(0, 1)).view(B, T)
            fl = torch.cat([geo_deg(z0, zh[:, 0])[:, None], geo_deg(zh[:, :-1].flatten(0, 1), zh[:, 1:].flatten(0, 1)).view(B, T - 1)], 1)
            acc[2] += (mv * m).sum(0).double() / n
            acc[4] += (fl * m).sum(0).double() / n
            full = mask.all(1)
            if full.any():
                feats_gen.append(traj_feat(zh[full]).cpu())
        E = torch.stack(E)
        ce = (E * m).sum(-1) / m.sum(-1)
        best = E[ce.argmin(0), torch.arange(B)]
        rm = geo_deg(z0[:, None].expand_as(zk).flatten(0, 1), zk.flatten(0, 1)).view(B, T)
        rf = torch.cat([geo_deg(z0, zk[:, 0])[:, None], geo_deg(zk[:, :-1].flatten(0, 1), zk[:, 1:].flatten(0, 1)).view(B, T - 1)], 1)
        for r, v in ((0, single), (1, best), (3, rm), (5, rf), (6, torch.ones_like(m))):
            acc[r] += (v * m).sum(0).double()
        full = mask.all(1)
        if full.any():
            feats_real.append(traj_feat(zk[full]).cpu())
    c = acc[6].clamp_min(1)
    pk = lambda r: (acc[r] / c)
    ratio = pk(2) / pk(3)
    fg, fr = pca(torch.cat(feats_gen)), pca(torch.cat(feats_real))
    res = {"single": float(pk(0).mean()), f"bo{n}": float(pk(1).mean()), "move": float(pk(2).mean()), "real_move": float(pk(3).mean()),
           "move_ratio_k_min": float(ratio.min()), "move_ratio_k_max": float(ratio.max()), "move_ratio": float(pk(2).mean() / pk(3).mean()),
           "flicker": float(pk(4).mean()), "real_flicker": float(pk(5).mean()), "fd": frechet(fg, fr),
           "single_k": [round(float(v), 3) for v in pk(0)], f"bo{n}_k": [round(float(v), 3) for v in pk(1)],
           "move_k": [round(float(v), 3) for v in pk(2)], "real_move_k": [round(float(v), 3) for v in pk(3)],
           "flicker_k": [round(float(v), 3) for v in pk(4)], "real_flicker_k": [round(float(v), 3) for v in pk(5)],
           "windows": len(W), "fd_windows_real": int(fr.shape[0]), "fd_windows_gen": int(fg.shape[0])}
    return res


def main():
    dev = torch.device("cuda")
    os.makedirs(args.out, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = True
    store = LatentStore(args.cache, args.classes, args.root, device=dev)
    global Z0
    Z0 = LatentStore(args.z0_cache, args.classes, args.root, device=dev).Z if args.z0_cache else None
    if Z0 is not None:
        assert Z0.shape == store.Z.shape, (Z0.shape, store.Z.shape)
    # PCA for the FD proxy, fit on train real full-length windows
    Wtr = [w for w in windows(store, "train") if w[1] == T]
    F = torch.cat([traj_feat(gather(store, Wtr[i:i + 64])[1]).cpu() for i in range(0, len(Wtr), 64)]).double()
    mu = F.mean(0)
    _, _, V = torch.pca_lowrank(F - mu, q=32, center=False)
    pca = lambda x: ((x.double() - mu) @ V).numpy()

    fn_paths = [q.strip() for q in json.load(open(args.framenet))[args.framenet_key]["ckpt"].split(":", 1)[1].split(",")]
    fnet = FrameNetEns(fn_paths, store, dev)
    tags = args.tags or [osp.basename(osp.dirname(osp.dirname(osp.dirname(c)))) + "/" + osp.basename(c)[:-3] for c in args.ff]
    ffs = {t: load_ff(c, dev) for t, c in zip(tags, args.ff)}
    res = {"ckpts": dict(zip(tags, args.ff)), "framenet_ckpts": fn_paths, "n": args.n, "steps": args.steps}

    def ff_gen(ff, sigma, g_scale, split, temp=1.0):
        def gen(z0, j, wins=None):
            if args.seed_per_window:  # one generator per window row, keyed by (window start frame, sample j, split)
                g = [torch.Generator(device=dev).manual_seed(win_seed(w[0], j, split)) for w in wins]
            else:
                g = torch.Generator(device=dev).manual_seed(args.seed * 1000 + j * 7 + (0 if split == "test" else 1))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                return ff.rollout(z0, T, steps=args.steps, sigma=sigma, guidance=g_scale, generator=g, temp=temp, method=args.method).float()
        return gen

    for sp in args.splits:
        W = windows(store, sp)
        res[sp] = {}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pass
        res[sp]["freeze"] = score(lambda z0, j, *_: z0[:, None].expand(z0.shape[0], T, *z0.shape[1:]), store, W, 1, pca)
        if not args.no_framenet:
            res[sp]["framenet_ens16"] = score(lambda z0, j, *_: fnet.clip(z0), store, W, 1, pca)
        for t, ff in ffs.items():
            for s in args.sigma:
                for gs, tp in PAIRS():
                    key = f"{t}|sig{s:g}|cfg{gs:g}|temp{tp:g}"
                    res[sp][key] = score(ff_gen(ff, s, gs, sp, tp), store, W, args.n, pca)
        for k, r in res[sp].items():
            bo = r.get(f"bo{args.n}", r.get("bo1"))
            print(f"{sp:5s} {k:50s} single {r['single']:.3f} best {bo:.3f} move {r['move']:.2f}/{r['real_move']:.2f} "
                  f"(k-ratio {r['move_ratio_k_min']:.2f}-{r['move_ratio_k_max']:.2f}) flick {r['flicker']:.2f}/{r['real_flicker']:.2f} fd {r['fd']:.2f}", flush=True)
        json.dump(res, open(osp.join(args.out, "results.json"), "w"), indent=1)

    if args.pix_clips or args.videos:
        decoded_eval(store, fnet, ffs, tags, res, dev)
        json.dump(res, open(osp.join(args.out, "results.json"), "w"), indent=1)


@torch.no_grad()
def decoded_eval(store, fnet, ffs, tags, res, dev):
    """Decode rollouts from frame 0 of `pix_split` clips (>= T+1 frames). LPIPS vs the REAL frames per horizon (truth =
    decoded true latents, i.e. the SE2 reconstruction ceiling), clip-level best-of-n LPIPS, pixel flicker; plus videos.
    Decode variants "p<0|1>a<deg>": p1 = re-project every token to SE2's per-token structure (zero mean, unit RMS over
    channels, as the encoder's LayerNorm produces) before decoding; a = the decoder's noise-angle conditioning."""
    from halfsphere.backbone import SE2Backbone
    from halfsphere.geometry import f as sph, project_tokens
    from halfsphere.metrics import HalfLPIPS
    bb = SE2Backbone.from_checkpoint(args.dec_job or args.job_dir, ckpt_fname=args.dec_ckpt or None, dev_dir=args.dec_dev_dir or args.dev_dir,
                                     device=dev, compute_dtype=torch.bfloat16)
    lp = HalfLPIPS(dev)

    def dec(z, v="p0a0"):
        proj, ang = v[1] == "1", float(v.split("a")[1])
        if proj:
            z = sph(project_tokens(z))
        return torch.cat([bb.decode(z[i:i + 33], ang) for i in range(0, z.shape[0], 33)]).float().clamp(-1, 1)
    V = args.dec_variants
    rows = [r for r in store.views(args.pix_split, False).tolist() if r[1] >= T + 1]
    n_eval = max(args.pix_clips, args.videos)
    rows = rows[:: max(1, len(rows) // n_eval)][:n_eval]
    vid_rows = set(range(0, len(rows), max(1, len(rows) // max(args.videos, 1)))[: args.videos]) if args.videos else set()
    t0 = tags[0]
    ff = ffs[t0]
    ZE = LatentStore(args.fn_cache, args.classes, args.root, device=dev).Z if args.fn_cache else None
    FN = (not args.no_framenet) or ZE is not None
    methods = ["truth"] + ([f"framenet_ens16|{v}" for v in V] if FN else []) + [f"ff_g{gs:g}_t{tp:g}|{v}" for gs, tp in PAIRS() for v in V]
    acc = {m: {"lp_k": torch.zeros(T, device=dev), "mv_k": torch.zeros(T, device=dev), "best": 0.0, "flick": 0.0, "n": 0, "per_clip": []} for m in methods}
    real_mv_k, real_flick = torch.zeros(T, device=dev), []
    pix_move = lambda x: (x[1:T + 1] - x[:1]).abs().mean(dim=(1, 2, 3)) / 2  # [T], 0..1 scale
    vids = []
    if args.feat_fd:  # local weights only (no downloads): DINOv3 from the HF cache, torchvision VGG16 from TORCH_HOME
        import torchvision
        from transformers import AutoModel
        dino = AutoModel.from_pretrained("facebook/dinov3-vits16plus-pretrain-lvd1689m", local_files_only=True).to(dev).eval()
        vgg = torchvision.models.vgg16()
        vgg.load_state_dict(torch.load(osp.join(os.environ["TORCH_HOME"], "hub/checkpoints/vgg16-397923af.pth"), map_location="cpu"))
        vgg = vgg.features.to(dev).eval()
        mu_in = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
        sd_in = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)

        @torch.no_grad()
        def feats(x):  # [F,3,H,W] in [-1,1] -> (dino CLS [F,384], vgg pool5 GAP [F,512])
            x = torch.nn.functional.interpolate((x + 1) / 2, size=224, mode="bicubic", align_corners=False).clamp(0, 1)
            x = (x - mu_in) / sd_in
            with torch.autocast("cuda", dtype=torch.bfloat16):
                d = dino(pixel_values=x).last_hidden_state[:, 0].float()
                v = vgg(x).float().mean(dim=(2, 3))
            return d.cpu().numpy(), v.cpu().numpy()
        F = {"real": []}  # method -> list over sample index -> list of per-clip (dino, vgg)
    for ri, (st, ln, _, cid, *_) in enumerate(rows):
        rel = store.meta[cid]["rel"]
        real = (read_clip(osp.join(args.root, "UCF-101", rel), store.fps, bb.image_size, T + 1).float() / 127.5 - 1).to(dev)
        real_mv_k += pix_move(real)
        real_flick.append(float((real[1:] - real[:-1]).abs().mean() / 2))
        z0 = (Z0 if Z0 is not None else store.Z)[st].float()[None]
        outs = {"truth": [dec(store.Z[st:st + T + 1].float())]}
        if FN:
            zf = ZE[st].float()[None] if ZE is not None else z0
            fn = torch.cat([zf, fnet.clip(zf)[0]])
            for v in V:
                outs[f"framenet_ens16|{v}"] = [dec(fn, v)]
        for gs, tp in PAIRS():
            zs = []
            for j in range(args.pix_samples):
                if args.seed_per_window:  # per (clip, sample): same seed / code path as the latent window at start 0
                    g = [torch.Generator(device=dev).manual_seed(win_seed(st, j, args.pix_split))]
                else:
                    g = torch.Generator(device=dev).manual_seed(500 + j)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    zh = ff.rollout(z0, T, steps=args.steps, sigma=args.sigma[0], guidance=gs, generator=g, temp=tp, method=args.method).float()
                zs.append(torch.cat([z0, zh[0]]))
            for v in V:
                outs[f"ff_g{gs:g}_t{tp:g}|{v}"] = [dec(z, v) for z in zs]
        if args.feat_fd:
            F["real"].append(feats(real[1:T + 1]))
            for m, xs in outs.items():
                F.setdefault(m, [[] for _ in xs])
                for j, x in enumerate(xs):
                    F[m][j].append(feats(x[1:T + 1]))
        for m, xs in outs.items():
            L = torch.stack([lp.full(x[1:T + 1], real[1:T + 1]) for x in xs])  # [n, T]
            a = acc[m]
            a["lp_k"] += L.mean(0)
            a["mv_k"] += torch.stack([pix_move(x) for x in xs]).mean(0)
            fl = float(np.mean([float((x[1:] - x[:-1]).abs().mean() / 2) for x in xs]))
            a["best"] += float(L.mean(1).min())
            a["flick"] += fl
            a["n"] += 1
            a["per_clip"].append({"clip": osp.basename(rel)[:-4], "lpips": float(L.mean()), "best": float(L.mean(1).min()), "flicker": fl})
        if ri in vid_rows:
            v0 = args.video_variant or V[0]
            mid = outs[f"framenet_ens16|{v0}"][0] if FN else outs["truth"][0]
            panels = [real[:T + 1], outs["truth"][0], mid] + outs[f"ff_g{PAIRS()[0][0]:g}_t{PAIRS()[0][1]:g}|{v0}"][: args.video_samples]
            name = f"ff_{osp.basename(rel)[:-4]}.mp4"
            if len(panels) == 6:  # 2 rows x 3: [real | truth | FrameNet] over [3 FrameFlow samples]
                grid = torch.cat([torch.cat(panels[:3], dim=-1), torch.cat(panels[3:], dim=-1)], dim=-2)
            else:
                grid = torch.cat(panels, dim=-1)
            write_mp4(grid.cpu(), osp.join(args.out, "videos", name), fps=store.fps)
            vids.append({"file": name, "clip": osp.basename(rel)[:-4]})
        del outs

    nb = lambda m: args.pix_samples if m.startswith("ff") else 1
    n = len(rows)
    res["decoded"] = {"split": args.pix_split, "clips": n, "samples": args.pix_samples, "tag": t0, "decoder": args.dec_job or args.job_dir,
                      "real": {"pix_flicker": float(np.mean(real_flick)), "pix_move_k": [round(float(v) / n, 5) for v in real_mv_k]},
                      **{m: {"lpips": float(a["lp_k"].mean() / a["n"]), "lpips_best": a["best"] / a["n"], "best_of": nb(m),
                             "pix_flicker": a["flick"] / a["n"], "lpips_k": [round(float(v) / a["n"], 4) for v in a["lp_k"]],
                             "pix_move_k": [round(float(v) / a["n"], 5) for v in a["mv_k"]],
                             "pix_move_ratio": float(a["mv_k"].sum() / real_mv_k.sum()), "per_clip": a["per_clip"]} for m, a in acc.items()}}
    if args.feat_fd:
        # FID-style Frechet distances vs the real frames of the same clips (horizons 1..T pooled). For each method every
        # sample index j is scored as its own set (same size as the real set) and averaged, so best-of-n is not rewarded.
        # dyn = DINOv3 feature change over 4 frames (f(x_{t+4}) - f(x_t)): a motion/temporal-statistics FD (FVD stand-in).
        def stack(lst, i):
            return np.concatenate([c[i] for c in lst])
        def dyn(lst):
            return np.concatenate([c[0][4:] - c[0][:-4] for c in lst])
        R = F["real"]
        ref = {"fd_dino": stack(R, 0), "fd_vgg": stack(R, 1), "fd_dyn": dyn(R)}
        fds = {}
        for m, sets in F.items():
            if m == "real":
                continue
            fds[m] = {k: float(np.mean([frechet({"fd_dino": lambda s: stack(s, 0), "fd_vgg": lambda s: stack(s, 1), "fd_dyn": dyn}[k](s), ref[k]) for s in sets]))
                      for k in ref}
            fds[m]["sets"] = len(sets)
        # split-half real-vs-real floor (clips 0::2 vs 1::2): the value a perfect generator would get at this sample size
        fds["real_halves"] = {"fd_dino": frechet(stack(R[0::2], 0), stack(R[1::2], 0)), "fd_vgg": frechet(stack(R[0::2], 1), stack(R[1::2], 1)),
                              "fd_dyn": frechet(dyn(R[0::2]), dyn(R[1::2]))}
        res["decoded"]["feat_fd"] = {"frames_per_set": int(ref["fd_dino"].shape[0]), **fds}
        for m, r in fds.items():
            print(f"featfd {m:28s} dino {r['fd_dino']:.2f} vgg {r['fd_vgg']:.3f} dyn {r['fd_dyn']:.2f}", flush=True)
    print(f"decoded real                         pix_flicker {np.mean(real_flick):.4f}", flush=True)
    for m in methods:
        r = res["decoded"][m]
        print(f"decoded {m:28s} lpips {r['lpips']:.4f} best{r['best_of']} {r['lpips_best']:.4f} pix_flicker {r['pix_flicker']:.4f} pix_move_ratio {r['pix_move_ratio']:.3f}", flush=True)
    if vids:
        res["videos"] = {"panels": ["real", "decoded truth", "FrameNet ens16" if FN else "decoded truth"] + [f"FrameFlow sample {j + 1}" for j in range(args.video_samples)],
                         "files": vids, "tag": t0, "guidance": PAIRS()[0][0], "temp": PAIRS()[0][1], "variant": args.video_variant or V[0]}


if __name__ == "__main__":
    main()
