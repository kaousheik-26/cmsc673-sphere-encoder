"""
Per-object evaluation of a trained camera adapter on held-out views of one object.

What it does
    Targets are the object's held-out views (view index % 7 == 3); every target is paired
    with --n_sources random training views as the single source photo. For each pair the
    adapter predicts the target tokens, and several decoding variants are scored:
      - a<A>            : decode the prediction at angle A in {0, 10, 20, 30} toward a fixed noise e
      - a<A>_loop<k>@<L>: then k in {1, 2} SE2 refinement loops (encode -> rotate toward e by
                          L in --loop_alphas -> decode)
      - chain_*         : (--chain) predict through a middle camera, src -> mid -> tgt
      - cyc_a<A>        : (--cycle_steps > 0) cycle-consistency latent refinement (cycle_refine)
      - copy_src        : baseline, decode the source tokens unchanged
      - ceiling         : decode the target's own tokens D(F(E(x_tgt)))
    Metrics: PSNR / SSIM / LPIPS on the full 256x256 image (white background).

Usage
    python -m se3d.routes.r3_adapter.eval --root <renders> --object <name> \
        --adapter <run>/adapter_best.pt --out <prefix> [--decoder_ckpt ...] [--chain] [--cycle_steps N]
    The architecture and camera normalisation come from <run>/config.json when it exists.
    Needs one CUDA GPU and the SE2 weights.

Outputs
    <prefix>.json: {"object", "n_pairs", "best_variant", "summary": {variant: {psnr, ssim, lpips}},
                    "n_per_variant"}
    <prefix>.png : up to 8 rows of  source | a0 | best variant | ceiling | GT.
"""
import argparse
import json
import os.path as osp

import numpy as np
import torch
import torch.nn.functional as F
from torchvision.utils import save_image

from se3d.eval.metrics import lpips, psnr, ssim
from se3d.geometry.cameras import look_at_w2c
from se3d.routes.r3_adapter.data import ObjaverseViews, camera_scale, held_out_views
from se3d.routes.r3_adapter.model import build_adapter, load_train_args
from se3d.se2.wrapper import SE2

BASELINES = ("copy_src", "ceiling")


def cycle_refine(se2, net, z_init, tok_src, K_src, K_tgt, w2c_tgt_rel_to_src, steps, lr=1e-2, mu=1.0, a_dec=0.0):
    """Latent-only test-time refinement: optimise the target latent z so that mapping
    D(z) BACK to the source camera with the frozen adapter reproduces the source
    tokens. Cameras for the reverse call are re-expressed relative to the target.

    Args:
        se2: SE2 wrapper (spherify / decode / encode_tokens).  net: frozen adapter.
        z_init [1,256,384]: spherified prediction.  tok_src [1,256,384]: source tokens.
        K_src, K_tgt [1,3,3]; w2c_tgt_rel_to_src [4,4]: target camera in the source frame.
        steps: Adam steps.  mu: weight of the cosine anchor to z_init.  a_dec: decoding angle.
    Returns: refined latent on the sphere, same shape as z_init.
    """
    dev = z_init.device
    # rigid change of reference (keeps the forward pass's normalised scale):
    # target becomes identity, source becomes inv(w2c_tgt)
    wt = w2c_tgt_rel_to_src.cpu().numpy().astype(np.float64)
    back = np.stack([np.linalg.inv(wt), np.eye(4)])  # [src rel. to tgt, tgt]
    w_t = torch.tensor(back[1:2], dtype=torch.float32, device=dev)[None]  # new source = target view
    w_s = torch.tensor(back[0:1], dtype=torch.float32, device=dev)[None]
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


def source_target_pairs(n_views, n_sources, max_view=0):
    """(source, target) view pairs: each held-out view (% 7 == 3) with n_sources distinct
    training views drawn by a fixed RNG (seed 0). max_view > 0 keeps only views < max_view."""
    nv = min(n_views, max_view) if max_view else n_views
    held = held_out_views(nv)
    train_v = [v for v in range(nv) if v not in held]
    rng = np.random.default_rng(0)
    return [(int(s), t) for t in held for s in rng.choice(train_v, n_sources, replace=False)]


def middle_camera_centre(cs, ct):
    """Camera centre halfway along the arc between centres cs and ct around the origin
    (radius = mean of both radii); None when the two are nearly opposite (cos < -0.95)."""
    if not (np.dot(cs, ct) / (np.linalg.norm(cs) * np.linalg.norm(ct)) > -0.95):  # also None for NaN
        return None
    cm = (cs / np.linalg.norm(cs) + ct / np.linalg.norm(ct))
    return cm / np.linalg.norm(cm) * 0.5 * (np.linalg.norm(cs) + np.linalg.norm(ct))


def relative_w2c(W_ref, W_tgt, W_all, cam_norm):
    """Target camera relative to a reference camera, translation scaled like training
    (camera_scale with the reference as source). Returns a 4x4 numpy array."""
    r = W_tgt @ np.linalg.inv(W_ref)
    r = r.copy()
    r[:3, 3] *= camera_scale(W_ref, W_all, cam_norm)
    return r


def summarise(res):
    """{variant: {metric: [values]}} -> {variant: {metric: mean}}."""
    return {k: {m: float(np.mean(v[m])) for m in v} for k, v in res.items()}


def best_variant(summ):
    """Adapter variant with the lowest mean LPIPS (baselines and chain variants excluded)."""
    return min((k for k in summ if k not in BASELINES and not k.startswith("chain")), key=lambda k: summ[k]["lpips"])


def build_parser():
    """Command-line options of the per-object evaluation."""
    p = argparse.ArgumentParser(description="Evaluate a camera adapter on held-out views of one object.")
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
    return p


def main():
    """Score one object: for every (source, target) view pair, predict the target view several ways and compare with the truth."""
    args = build_parser().parse_args()
    se2 = SE2("large-fdlite-256", decoder_ckpt=args.decoder_ckpt)
    # architecture and size from the checkpoint's own training config (CLI sizes only as a fallback)
    ca = load_train_args(args.adapter, {"width": args.width, "depth": args.depth, "heads": args.heads})
    net = build_adapter(ca).cuda().eval()
    net.load_state_dict(torch.load(args.adapter, map_location="cpu", weights_only=True))
    cam_norm = ca.get("cam_norm", "all_views")
    meta = json.load(open(osp.join(args.root, args.object, "cameras.json")))
    pairs = source_target_pairs(len(meta["frames"]), args.n_sources, args.max_view)
    ds = ObjaverseViews(args.root, [args.object], 1, 1, cam_norm=cam_norm)
    res, imgs = {}, {}
    e = se2.sample_noise(1, torch.Generator(device="cuda").manual_seed(0))
    for (s, t) in pairs:
        ds.src_views, ds.tgt_views = [s], [t]  # one-element pools -> the item is exactly (s, t)
        it = ds[0]
        x = it["x"].cuda()
        with torch.no_grad():
            tok = se2.encode_tokens(x * 2 - 1)
            pred = net(tok[None, :1], it["K"][None, :1].cuda(), it["w2c"][None, :1].cuda(),
                       it["K"][None, 1:].cuda(), it["w2c"][None, 1:].cuda())[0].float()
            z = se2.spherify(pred)
            gt = x[1:2]
            # reference rows: copy the source view (lower bound) and SE2 re-draw of the true view (upper bound)
            variants = {"copy_src": se2.to01(se2.decode(se2.spherify(tok[:1]), None, 0.0)),
                        "ceiling": se2.to01(se2.decode(se2.spherify(tok[1:2]), None, 0.0))}
            # our prediction decoded at several SE2 angles a (a > 0 pulls the latent toward SE2's image prior);
            # loop variants re-encode and decode again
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
                cm = middle_camera_centre(cs, ct)
                if cm is not None:
                    Wm = look_at_w2c(cm)
                    Kt = it["K"][1:2].cuda()

                    def rel_to(W_ref, W_tgt):
                        """Camera W_tgt expressed relative to camera W_ref, with the adapter's own normalisation (4x4 tensor on GPU)."""
                        return torch.tensor(relative_w2c(W_ref, W_tgt, Wr, cam_norm), dtype=torch.float32, device="cuda")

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
    # mean scores per variant; the best variant (lowest LPIPS) is shown in the image grid
    summ = summarise(res)
    best = best_variant(summ)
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
