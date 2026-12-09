"""Review A / task 1: pixel-space reference baselines on the decoded-eval clips (test 42, val 19), frames 1..32 vs real 1..32.

Methods (every method is a 33-frame clip x[0..32]; frame 0 is the method's own frame 0):
  freeze          decoded encoder z0 copied 33x
  freeze_real     real frame 0 pixels copied 33x (no SE2 round trip)
  random_clip     decoded encoder latents of frames 0..32 of a random TRAIN HorseRiding clip (3 draws, seeds 0,1,2).
                  Two frame-0 conventions for flicker / motion: '|own0' = the random clip's own frame 0; '|cond0' = frame 0
                  replaced by the decoded conditioning z0 of the test clip (what a generator that ignores z0 would output).
                  LPIPS / FD only use frames 1..32 so they are identical for both.
  truth_enc       decoded encoder latents (frames 0..32)
  truth_srch      decoded smooth-search latents (frames 0..32; frame-0 latent is the leaky searched one, irrelevant for 1..32)
Metrics copied from scripts/eval_frameflow.py decoded_eval (same decoder, LPIPS, pixel flicker incl. 0->1, pixel motion,
FD-DINOv3 / FD-VGG16 / FD-dyn per sample set vs the real frames 1..32 of the same clips, split-half real floor).
"""
import argparse
import json
import os
import os.path as osp

import numpy as np
import torch

from spherevideo.ucf101 import LatentStore, read_clip

p = argparse.ArgumentParser()
p.add_argument("--out", required=True)
p.add_argument("--cache", default="workspace/ucf101_cache/fps8_imagenet256")
p.add_argument("--srch_cache", default="workspace/ucf101_cache/search_smooth")
p.add_argument("--root", default="workspace/datasets/ucf101")
p.add_argument("--splits", nargs="+", default=["test", "val"])
p.add_argument("--dec_job", default="sphere2-dinov3-vits16plus-pretrain-lvd1689m-base-imagenet-256px-ucf1")
p.add_argument("--dec_ckpt", default="ep0015.pth")
p.add_argument("--dec_dev_dir", default="workspace/decft")
p.add_argument("--draws", type=int, default=3)
args = p.parse_args()
T = 32


def frechet(a, b):
    from scipy import linalg
    mu1, mu2 = a.mean(0), b.mean(0)
    s1, s2 = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    cs, _ = linalg.sqrtm(s1 @ s2, disp=False)
    return float(((mu1 - mu2) ** 2).sum() + np.trace(s1 + s2 - 2 * cs.real))


@torch.no_grad()
def main():
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    from halfsphere.backbone import SE2Backbone
    from halfsphere.metrics import HalfLPIPS
    import torchvision
    from transformers import AutoModel
    store = LatentStore(args.cache, ["HorseRiding"], args.root, device=dev)
    ZS = LatentStore(args.srch_cache, ["HorseRiding"], args.root, device=dev).Z
    assert ZS.shape == store.Z.shape
    bb = SE2Backbone.from_checkpoint(args.dec_job, ckpt_fname=args.dec_ckpt, dev_dir=args.dec_dev_dir, device=dev, compute_dtype=torch.bfloat16)
    lp = HalfLPIPS(dev)

    def dec(z):
        return torch.cat([bb.decode(z[i:i + 33], 0.0) for i in range(0, z.shape[0], 33)]).float().clamp(-1, 1)

    dino = AutoModel.from_pretrained("facebook/dinov3-vits16plus-pretrain-lvd1689m", local_files_only=True).to(dev).eval()
    vgg = torchvision.models.vgg16()
    vgg.load_state_dict(torch.load(osp.join(os.environ["TORCH_HOME"], "hub/checkpoints/vgg16-397923af.pth"), map_location="cpu"))
    vgg = vgg.features.to(dev).eval()
    mu_in = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    sd_in = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)

    def feats(x):  # identical to eval_frameflow.decoded_eval
        x = torch.nn.functional.interpolate((x + 1) / 2, size=224, mode="bicubic", align_corners=False).clamp(0, 1)
        x = (x - mu_in) / sd_in
        with torch.autocast("cuda", dtype=torch.bfloat16):
            d = dino(pixel_values=x).last_hidden_state[:, 0].float()
            v = vgg(x).float().mean(dim=(2, 3))
        return d.cpu().numpy(), v.cpu().numpy()

    pix_move = lambda x: (x[1:T + 1] - x[:1]).abs().mean(dim=(1, 2, 3)) / 2
    flick = lambda x: float((x[1:] - x[:-1]).abs().mean() / 2)
    train_rows = [r for r in store.views("train", False).tolist() if r[1] >= T + 1]
    res = {"train_pool_clips": len(train_rows), "decoder": f"{args.dec_job}/{args.dec_ckpt}"}
    dec_cache = {}

    def dec_train(st):
        if st not in dec_cache:
            dec_cache[st] = dec(store.Z[st:st + T + 1].float()).half()
        return dec_cache[st].float()

    for sp in args.splits:
        rows = [r for r in store.views(sp, False).tolist() if r[1] >= T + 1]
        rng = [np.random.default_rng(1000 + d) for d in range(args.draws)]
        draws = [[train_rows[i][0] for i in g.integers(0, len(train_rows), len(rows))] for g in rng]
        M = ["freeze", "freeze_real", "truth_enc", "truth_srch"] + [f"random_clip|{c}" for c in ("own0", "cond0")]
        acc = {m: {"lp_k": torch.zeros(T, device=dev), "mv_k": torch.zeros(T, device=dev), "flick": [], "lp_clip": []} for m in M}
        real_mv_k, real_flick = torch.zeros(T, device=dev), []
        Fe = {"real": [], **{m: None for m in M}}
        for ri, (st, ln, _, cid, *_) in enumerate(rows):
            rel = store.meta[cid]["rel"]
            real = (read_clip(osp.join(args.root, "UCF-101", rel), store.fps, bb.image_size, T + 1).float() / 127.5 - 1).to(dev)
            assert real.shape[0] == T + 1, (rel, real.shape)
            real_mv_k += pix_move(real)
            real_flick.append(flick(real))
            te = dec(store.Z[st:st + T + 1].float())
            outs = {"freeze": [te[:1].expand(T + 1, -1, -1, -1)], "freeze_real": [real[:1].expand(T + 1, -1, -1, -1)],
                    "truth_enc": [te], "truth_srch": [dec(ZS[st:st + T + 1].float())]}
            rc = [dec_train(d[ri]) for d in draws]
            outs["random_clip|own0"] = rc
            outs["random_clip|cond0"] = [torch.cat([te[:1], x[1:]]) for x in rc]
            Fe["real"].append(feats(real[1:T + 1]))
            for m, xs in outs.items():
                if m == "random_clip|cond0":  # frames 1..32 identical to own0 -> same features
                    continue
                if Fe[m] is None:
                    Fe[m] = [[] for _ in xs]
                for j, x in enumerate(xs):
                    Fe[m][j].append(feats(x[1:T + 1]))
            for m, xs in outs.items():
                L = torch.stack([lp.full(x[1:T + 1], real[1:T + 1]) for x in xs])
                a = acc[m]
                a["lp_k"] += L.mean(0)
                a["mv_k"] += torch.stack([pix_move(x) for x in xs]).mean(0)
                a["flick"].append(float(np.mean([flick(x) for x in xs])))
                a["lp_clip"].append(float(L.mean()))
            print(f"{sp} {ri + 1}/{len(rows)} {osp.basename(rel)}", flush=True)
        n = len(rows)
        R = {"clips": n, "clip_names": [osp.basename(store.meta[r[3]]["rel"])[:-4] for r in rows],
             "random_draw_train_starts": draws,
             "real": {"pix_flicker": float(np.mean(real_flick)), "pix_move_mean": float(real_mv_k.mean() / n),
                      "pix_move_k": [round(float(v) / n, 5) for v in real_mv_k]}}
        for m, a in acc.items():
            R[m] = {"lpips": float(a["lp_k"].mean() / n), "lpips_clip_sd": float(np.std(a["lp_clip"])),
                    "lpips_k": [round(float(v) / n, 4) for v in a["lp_k"]], "pix_flicker": float(np.mean(a["flick"])),
                    "pix_flicker_ratio": float(np.mean(a["flick"]) / np.mean(real_flick)),
                    "pix_move_mean": float(a["mv_k"].mean() / n), "pix_move_ratio": float(a["mv_k"].sum() / real_mv_k.sum()),
                    "pix_move_k": [round(float(v) / n, 5) for v in a["mv_k"]]}

        def stack(lst, i):
            return np.concatenate([c[i] for c in lst])

        def dyn(lst):
            return np.concatenate([c[0][4:] - c[0][:-4] for c in lst])
        get = {"fd_dino": lambda s: stack(s, 0), "fd_vgg": lambda s: stack(s, 1), "fd_dyn": dyn}
        ref = {k: g(Fe["real"]) for k, g in get.items()}
        fds = {}
        for m, sets in Fe.items():
            if m == "real" or sets is None:
                continue
            per = {k: [frechet(get[k](s), ref[k]) for s in sets] for k in ref}
            fds[m] = {k: float(np.mean(v)) for k, v in per.items()}
            fds[m]["per_set"] = per
            fds[m]["sets"] = len(sets)
        Rr = Fe["real"]
        fds["real_halves"] = {k: frechet(get[k](Rr[0::2]), get[k](Rr[1::2])) for k in ref}
        R["feat_fd"] = {"frames_per_set": int(ref["fd_dino"].shape[0]), **fds}
        res[sp] = R
        print(f"== {sp}: real flicker {R['real']['pix_flicker']:.4f}", flush=True)
        for m in M:
            r = R[m]
            fm = fds.get(m.replace("|cond0", "|own0"), {})
            print(f"{sp} {m:20s} lpips {r['lpips']:.4f} flick {r['pix_flicker']:.4f} move_ratio {r['pix_move_ratio']:.3f} "
                  f"fd_dino {fm.get('fd_dino', float('nan')):.2f} fd_vgg {fm.get('fd_vgg', float('nan')):.3f} fd_dyn {fm.get('fd_dyn', float('nan')):.2f}", flush=True)
        print(f"{sp} real_halves {fds['real_halves']}", flush=True)
        os.makedirs(osp.dirname(args.out), exist_ok=True)
        json.dump(res, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
