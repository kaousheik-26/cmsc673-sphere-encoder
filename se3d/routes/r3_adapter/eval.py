"""
Per-object evaluation of a trained R3 adapter on its HELD-OUT target views
(view index % 7 == 3), every held-out view paired with several training-view
sources. Decoding variants: angle a in {0,10,20,30}, then 0-2 SE2 refinement
loops (encode -> rotate toward the shared e by a_loop -> decode) at a_loop in
{20, 40}. Reports PSNR / SSIM / LPIPS (full image, white background) per variant,
plus the copy-source baseline and the ceiling D(F(E(x_tgt))).
Usage: python -m se3d.routes.r3_adapter.eval --root ... --object ... --adapter ... [--decoder_ckpt ...]
"""
import argparse
import json
import os.path as osp

import numpy as np
import torch
from torchvision.utils import save_image

from se3d.eval.metrics import lpips, psnr, ssim
from se3d.geometry.cameras import look_at_w2c
from se3d.routes.r3_adapter.data import ObjaverseViews, camera_scale, normalise_cameras
import torch.nn.functional as F
from se3d.routes.r3_adapter.model import build_adapter
from se3d.se2.wrapper import SE2


def cycle_refine(se2, net, z_init, tok_src, K_src, K_tgt, w2c_tgt_rel_to_src, steps, lr=1e-2, mu=1.0, a_dec=0.0):
    """Latent-only test-time refinement: optimise the target latent z so that mapping
    D(z) BACK to the source camera with the frozen adapter reproduces the source
    tokens. Cameras for the reverse call are re-expressed relative to the target."""
    # rigid change of reference (keeps the forward pass's normalised scale):
    # target becomes identity, source becomes inv(w2c_tgt)
    wt = w2c_tgt_rel_to_src.cpu().numpy().astype(np.float64)
    back = np.stack([np.linalg.inv(wt), np.eye(4)])  # [src rel. to tgt, tgt]
    w_t = torch.tensor(back[1:2], dtype=torch.float32, device="cuda")[None]  # new source = target view
    w_s = torch.tensor(back[0:1], dtype=torch.float32, device="cuda")[None]
    u = z_init.clone().requires_grad_(True)
    opt = torch.optim.Adam([u], lr=lr)
    for _ in range(steps):
        z = se2.spherify(u)
        x = se2.decode(z, None, a_dec) * 0.5 + 0.5
        tok_t = se2.encode_tokens(x * 2 - 1)
        pred_src = net(tok_t[None], K_tgt[None], w_t, K_src[None], w_s)[0].float()
        l_cyc = F.smooth_l1_loss(pred_src, tok_src, beta=0.1) + (1 - F.cosine_similarity(pred_src, tok_src, dim=-1).mean())
        cosz = (z * z_init).flatten(1).sum(1) / (z.flatten(1).norm(dim=1) * z_init.flatten(1).norm(dim=1))
        loss = l_cyc + mu * 2 * (1 - cosz).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return se2.spherify(u.detach())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    p.add_argument("--object", required=True)
    p.add_argument("--adapter", required=True)
    p.add_argument("--decoder_ckpt", default=None)
    p.add_argument("--width", type=int, default=512)
    p.add_argument("--depth", type=int, default=8)
    p.add_argument("--heads", type=int, default=8)
    p.add_argument("--n_sources", type=int, default=4, help="training-view sources per held-out target")
    p.add_argument("--cycle_steps", type=int, default=0, help=">0: add cycle-consistency latent refinement variants")
    p.add_argument("--loop_alphas", type=float, nargs="+", default=[20, 40],
                   help="SE2 encode -> rotate(a) -> decode loops after the prediction")
    p.add_argument("--chain", action="store_true",
                   help="also predict through the middle camera: src -> mid -> tgt (latent only, and with decode/encode at mid)")
    p.add_argument("--max_view", type=int, default=0,
                   help=">0: score only views < max_view (same held-out targets/sources as a smaller render set)")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    se2 = SE2("large-fdlite-256", decoder_ckpt=args.decoder_ckpt)
    cfgp_ = osp.join(osp.dirname(args.adapter), "config.json")
    ca = json.load(open(cfgp_))["args"] if osp.exists(cfgp_) else {"width": args.width, "depth": args.depth, "heads": args.heads}
    net = build_adapter(ca).cuda().eval()  # architecture and size from its own training config
    net.load_state_dict(torch.load(args.adapter, map_location="cpu", weights_only=True))
    meta = json.load(open(osp.join(args.root, args.object, "cameras.json")))
    nv = len(meta["frames"])
    if args.max_view:
        nv = min(nv, args.max_view)
    held = [v for v in range(nv) if v % 7 == 3]
    train_v = [v for v in range(nv) if v not in held]
    rng = np.random.default_rng(0)
    pairs = [(int(s), t) for t in held for s in rng.choice(train_v, args.n_sources, replace=False)]
    cfgp = osp.join(osp.dirname(args.adapter), "config.json")
    cam_norm = json.load(open(cfgp))["args"].get("cam_norm", "all_views") if osp.exists(cfgp) else "all_views"
    ds = ObjaverseViews(args.root, [args.object], 1, 1, cam_norm=cam_norm)
    res, imgs = {}, {}
    e = se2.sample_noise(1, torch.Generator(device="cuda").manual_seed(0))
    for (s, t) in pairs:
        ds.src_views, ds.tgt_views = [s], [t]
        it = ds[0]
        x = it["x"].cuda()
        with torch.no_grad():
            tok = se2.encode_tokens(x * 2 - 1)
            pred = net(tok[None, :1], it["K"][None, :1].cuda(), it["w2c"][None, :1].cuda(),
                       it["K"][None, 1:].cuda(), it["w2c"][None, 1:].cuda())[0].float()
            z = se2.spherify(pred)
            gt = x[1:2]
            variants = {"copy_src": se2.to01(se2.decode(se2.spherify(tok[:1]), None, 0.0)),
                        "ceiling": se2.to01(se2.decode(se2.spherify(tok[1:2]), None, 0.0))}
            for a in (0, 10, 20, 30):
                xa = se2.to01(se2.decode(se2.rotate(z, e, a) if a else z, None, a))
                variants[f"a{a}"] = xa
                for al in args.loop_alphas:
                    xr = xa
                    for k in (1, 2):
                        xr = se2.to01(se2.decode(se2.rotate(se2.encode(xr * 2 - 1), e, al), None, al))
                        variants[f"a{a}_loop{k}@{al}"] = xr
            if args.chain:
                # middle camera in WORLD space: centre on the arc between source and target around the
                # object (origin), radius averaged, looking at the origin (z up); cameras then re-expressed
                # with the adapter's own normalisation
                Wr = np.stack([np.array(f["w2c"], dtype=np.float64) for f in meta["frames"]])
                cs, ct = (np.linalg.inv(Wr[s_])[:3, 3] for s_ in (s, t))
                if np.dot(cs, ct) / (np.linalg.norm(cs) * np.linalg.norm(ct)) > -0.95:
                    cm = (cs / np.linalg.norm(cs) + ct / np.linalg.norm(ct))
                    cm = cm / np.linalg.norm(cm) * 0.5 * (np.linalg.norm(cs) + np.linalg.norm(ct))
                    Wm = look_at_w2c(cm)
                    Kt = it["K"][1:2].cuda()

                    def rel_to(W_ref, W_tgt):
                        r = W_tgt @ np.linalg.inv(W_ref)
                        r = r.copy()
                        r[:3, 3] *= camera_scale(W_ref, Wr, cam_norm)
                        return torch.tensor(r, dtype=torch.float32, device="cuda")

                    I4 = torch.eye(4, device="cuda")
                    tok_m = net(tok[None, :1], it["K"][None, :1].cuda(), I4[None, None], Kt[None], rel_to(Wr[s], Wm)[None, None])[0].float()
                    for nm, tm in (("chain_latent", tok_m),
                                   ("chain_decenc", se2.encode_tokens(se2.decode(se2.spherify(tok_m), None, 0.0).clamp(-1, 1)))):
                        p2 = net(tm[None], Kt[None], I4[None, None], Kt[None], rel_to(Wm, Wr[t])[None, None])[0].float()
                        variants[nm] = se2.to01(se2.decode(se2.spherify(p2), None, 0.0))
            if args.cycle_steps > 0:
                with torch.enable_grad():
                    zc = cycle_refine(se2, net.requires_grad_(False), z, tok[:1], it["K"][:1].cuda(),
                                      it["K"][1:].cuda(), it["w2c"][1].cuda(), args.cycle_steps)
                for a in (0, 20, 30):
                    variants[f"cyc_a{a}"] = se2.to01(se2.decode(se2.rotate(zc, e, a) if a else zc, None, a))
            for name, img in variants.items():
                r = res.setdefault(name, {"psnr": [], "ssim": [], "lpips": []})
                r["psnr"].append(psnr(img, gt).item())
                r["ssim"].append(ssim(img, gt).item())
                r["lpips"].append(lpips(img, gt).item())
                imgs.setdefault(name, []).append(img[0])
            imgs.setdefault("src", []).append(x[0])
            imgs.setdefault("gt", []).append(gt[0])
    summ = {k: {m: float(np.mean(v[m])) for m in v} for k, v in res.items()}
    best = min((k for k in summ if k not in ("copy_src", "ceiling") and not k.startswith("chain")), key=lambda k: summ[k]["lpips"])
    n_per = {k: len(v["lpips"]) for k, v in res.items()}
    out = {"object": args.object, "n_pairs": len(pairs), "best_variant": best, "summary": summ, "n_per_variant": n_per}
    json.dump(out, open(args.out + ".json", "w"), indent=1)
    sel = list(range(0, len(pairs), args.n_sources))[:8]  # one source per held-out target
    rows = [torch.stack([imgs[k][i] for k in ("src", "a0", best, "ceiling", "gt")]) for i in sel]
    save_image(torch.cat(rows), args.out + ".png", nrow=5)
    for k in ["copy_src", "a0", "a20", best, "ceiling"]:
        print(f"{k:22s} PSNR {summ[k]['psnr']:.2f} SSIM {summ[k]['ssim']:.3f} LPIPS {summ[k]['lpips']:.3f}")
    print("BEST", best, "R3_EVAL_DONE")


if __name__ == "__main__":
    main()
