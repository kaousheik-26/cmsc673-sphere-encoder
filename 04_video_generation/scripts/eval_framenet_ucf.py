"""Held-out evaluation of FrameNet checkpoints on UCF-101 latents (train subset / val / test), vs freeze.

Per-horizon geodesic error (deg) on fixed windows (start 0 and every --start_every_s), plus rollout videos
from frame 0 of test clips: [real pixels | decoded true latent | decoded prediction].

  python 04_video_generation/scripts/eval_framenet_ucf.py --ckpts runA/ckpt/top/step_*.pt --tags A1 A2 --out workspace/runs/ucf_hr/eval
"""
import argparse
import json
import os
import os.path as osp

import torch

from spherevideo.clips import write_mp4
import glob

from halfsphere.geometry import f as spherify
from spherevideo.baselines import MeanShrink, ShrinkResidual, fit_alpha, geo_deg
from spherevideo.framenet import FrameNet
from spherevideo.ucf101 import LatentStore, read_clip

p = argparse.ArgumentParser()
p.add_argument("--ckpts", nargs="+", required=True)
p.add_argument("--tags", nargs="+", default=None)
p.add_argument("--out", required=True)
p.add_argument("--cache", default="workspace/ucf101_cache/fps8_imagenet256")
p.add_argument("--root", default="workspace/datasets/ucf101")
p.add_argument("--classes", nargs="+", default=["HorseRiding"])
p.add_argument("--splits", nargs="+", default=["train", "val", "test"])
p.add_argument("--start_every_s", type=float, default=1.0)
p.add_argument("--ensembles", nargs="*", default=[], help="name=glob: average predictions (on the sphere) of all matching ckpts")
p.add_argument("--mean_shrink", type=int, default=1, help="also score the no-network baseline slerp(z0, class mean, a_k), a_k fit on train")
p.add_argument("--videos", type=int, default=4, help="test clips to render (0 = none)")
p.add_argument("--dev_dir", default="workspace")
p.add_argument("--job_dir", default="sphere2-base-imagenet-256px")
args = p.parse_args()


def load(path, store, dev):
    ck = torch.load(path, map_location=dev, weights_only=False)
    a = ck["args"]
    net = FrameNet(token_dim=store.latent_shape[-1], n_tokens=store.latent_shape[-2], width=a["width"], depth=a["depth"],
                   heads=a["heads"], arch=a["arch"]).to(dev).eval()
    net.load_state_dict(ck["net"])
    if a.get("base", "z0") == "shrink":
        net = ShrinkResidual(net, MeanShrink(ck["shrink"]["mu"].to(dev), ck["shrink"]["alpha"].to(dev), a["horizon"])).eval()
    return net, a, ck.get("step")


class Ensemble(torch.nn.Module):
    def __init__(self, nets):
        super().__init__()
        self.nets = torch.nn.ModuleList(nets)

    def forward(self, z0, t):
        return spherify(torch.stack([n(z0, t).float() for n in self.nets]).mean(0))


@torch.no_grad()
def per_k(net, store, split, H, amp):
    W = store.eval_windows(split, H, args.start_every_s)
    P = torch.tensor([(s, s + k, k) for s, km, _ in W for k in range(1, km + 1)], device=store.device)
    acc = torch.zeros(3, H + 1, dtype=torch.float64, device=store.device)
    clip_err = {}
    for i in range(0, P.shape[0], 512):
        s, t, k = P[i:i + 512].unbind(1)
        z0, zt = store.Z[s].float(), store.Z[t].float()
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bool(amp)):
            zp = net(z0, k.float() / H)
        acc[0].index_add_(0, k, geo_deg(zp, zt).double())
        acc[1].index_add_(0, k, geo_deg(z0, zt).double())
        acc[2].index_add_(0, k, torch.ones_like(k, dtype=torch.float64))
    n = acc[2, 1:].clamp_min(1)
    m, f = (acc[0, 1:] / n).tolist(), (acc[1, 1:] / n).tolist()
    return {"err": sum(m) / H, "freeze": sum(f) / H, "err_k": [round(v, 3) for v in m], "freeze_k": [round(v, 3) for v in f],
            "n_windows": len(W), "n_clips": len({w[2] for w in W})}


def main():
    dev = torch.device("cuda")
    os.makedirs(args.out, exist_ok=True)
    store = LatentStore(args.cache, args.classes, args.root, device=dev)
    tags = args.tags or [osp.basename(osp.dirname(osp.dirname(osp.dirname(c)))) + ":" + osp.basename(c) for c in args.ckpts]
    res, nets = {}, {}
    todo = [(t, [c]) for t, c in zip(tags, args.ckpts)]
    for e in args.ensembles:
        name, pats = e.split("=", 1)
        paths = sorted({q for pat in pats.split() for q in glob.glob(pat)})
        if not paths:
            raise FileNotFoundError(f"ensemble {name}: no checkpoints match {pats}")
        todo.append((name, paths))
    if args.mean_shrink:
        todo.insert(0, ("mean_shrink", None))
    for tag, paths in todo:
        if paths is None:
            H0 = 32
            mu = store.class_means("train")
            ms = MeanShrink(mu, fit_alpha(store, mu[0], H0), H0)
            res[tag] = {"alpha_k": [round(float(v), 3) for v in ms.alpha[1:]], "horizon": H0}
            for sp in args.splits:
                r = per_k(ms, store, sp, H0, 0)
                res[tag][sp] = r
                print(f"{tag:40s} {sp:5s} err {r['err']:.3f}  freeze {r['freeze']:.3f}  gain {r['freeze'] - r['err']:+.3f} deg  "
                      f"(k=1 {r['err_k'][0]:.2f}/{r['freeze_k'][0]:.2f}, k={H0} {r['err_k'][-1]:.2f}/{r['freeze_k'][-1]:.2f}; {r['n_clips']} clips)")
            nets[tag] = (ms, H0)
            continue
        loaded = [load(c, store, dev) for c in paths]
        net, a, step = (loaded[0] if len(loaded) == 1 else (Ensemble([l[0] for l in loaded]), loaded[0][1], len(loaded)))
        path = paths[0] if len(paths) == 1 else f"{len(paths)} ckpts: " + ", ".join(paths)
        H = a["horizon"]
        res[tag] = {"ckpt": path, "step": step, "horizon": H, "fps": store.fps}
        for sp in args.splits:
            r = per_k(net, store, sp, H, a.get("amp", 1))
            res[tag][sp] = r
            print(f"{tag:40s} {sp:5s} err {r['err']:.3f}  freeze {r['freeze']:.3f}  gain {r['freeze'] - r['err']:+.3f} deg  "
                  f"(k=1 {r['err_k'][0]:.2f}/{r['freeze_k'][0]:.2f}, k={H} {r['err_k'][-1]:.2f}/{r['freeze_k'][-1]:.2f}; {r['n_clips']} clips)")
        nets[tag] = (net, H)
    json.dump(res, open(osp.join(args.out, "results.json"), "w"), indent=1)
    if args.videos:
        from halfsphere.backbone import SE2Backbone
        bb = SE2Backbone.from_checkpoint(args.job_dir, dev_dir=args.dev_dir, device=dev, compute_dtype=torch.bfloat16)
        rows = store.views("test", False)[:: max(1, store.n_clips("test") // args.videos)][: args.videos].tolist()
        for st, ln, _, cid, *_ in rows:
            rel = store.meta[cid]["rel"]
            for tag, (net, H) in nets.items():
                T = min(H + 1, ln)
                k = torch.arange(T, device=dev)
                z0 = store.Z[st].float()[None].expand(T, *store.latent_shape)
                with torch.no_grad():
                    zp = net(z0, k.float() / H)
                    dec = lambda z: torch.cat([bb.decode(z[i:i + 16], 0.0) for i in range(0, T, 16)]).float().cpu()
                    real = read_clip(osp.join(args.root, "UCF-101", rel), store.fps, bb.image_size, T).float() / 127.5 - 1
                    frames = torch.cat([real[:T], dec(store.Z[st:st + T].float()), dec(zp)], dim=-1)
                name = f"{tag.replace(':', '_').replace('/', '_')}_{osp.basename(rel)[:-4]}.mp4"
                write_mp4(frames, osp.join(args.out, "videos", name), fps=store.fps)
        print(f"videos in {osp.join(args.out, 'videos')}")


if __name__ == "__main__":
    main()
