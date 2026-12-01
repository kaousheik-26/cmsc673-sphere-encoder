"""
One photo -> many views with a per-object R3 adapter -> Gaussian splat fitted on OUR
views -> smooth 360 video next to the true views (frozen SE2 encoder/decoder).
Views for the GS fit: elevation rings (default 0/20/40) x azimuth every 10 deg.
GS init = visual hull of our own views (no GT). Video path: `--frames` cameras over
360 deg at `--path_elev` (between the rings, so the GS is tested off its training views).
Outputs: <out>.mp4 (input | true | ours direct | ours GS), <out>.json (path metrics of
both vs true), <out>.png (every 15th path frame: true / direct / GS).
"""
import argparse
import json
import os.path as osp

import numpy as np
import torch

from se3d.data.render_gso import GSO_RAW, SD_MESHES
from se3d.eval.gs_video import visual_hull_points, write_panels
from se3d.eval.metrics import lpips, psnr, ssim
from se3d.geometry.cameras import orbit_w2c, syncdreamer_K
from se3d.geometry.render_mesh import Renderer, TexturedMesh
from se3d.gs.fit_gsplat import fit_gs, render_gs
from se3d.routes.r3_adapter.data import camera_scale, load_rgba_white
from se3d.routes.r3_adapter.model import build_adapter
from se3d.se2.wrapper import SE2


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="/fs/nexus-scratch/vinayakg/se3d/data/overfit")
    p.add_argument("--object", required=True)
    p.add_argument("--adapter", required=True)
    p.add_argument("--alpha", type=float, default=10.0)
    p.add_argument("--src_view", type=int, default=0)
    p.add_argument("--rings", type=float, nargs="+", default=[0.0, 20.0, 40.0])
    p.add_argument("--az_step", type=float, default=10.0)
    p.add_argument("--path_elev", type=float, default=25.0)
    p.add_argument("--frames", type=int, default=120)
    p.add_argument("--gs_iters", type=int, default=6000)
    p.add_argument("--sh_degree", type=int, default=1, help="0 = no view-dependent colour (our views disagree a little)")
    p.add_argument("--gs_lpips", type=float, default=0.0)
    p.add_argument("--refine_alphas", type=float, nargs="*", default=[],
                   help="splat <-> SE2 clean-up rounds: render splat -> SE2 projector at this angle -> refit splat")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    meta = json.load(open(osp.join(args.root, args.object, "cameras.json")))
    fr = meta["frames"]
    W_all = np.stack([np.array(f["w2c"], dtype=np.float64) for f in fr])
    T0 = np.linalg.inv(W_all[args.src_view])
    cfgp = osp.join(osp.dirname(args.adapter), "config.json")
    cam_norm = json.load(open(cfgp))["args"].get("cam_norm", "all_views") if osp.exists(cfgp) else "all_views"
    s = camera_scale(W_all[args.src_view], W_all, cam_norm)  # same normalisation as training

    def rel(w):
        r = (w @ T0).copy()
        r[:3, 3] *= s
        return r

    K = syncdreamer_K(256)
    Kt = torch.tensor(K, dtype=torch.float32, device="cuda")
    se2 = SE2("large-fdlite-256")
    cfgp_ = osp.join(osp.dirname(args.adapter), "config.json")
    ca = json.load(open(cfgp_))["args"] if osp.exists(cfgp_) else {}
    net = build_adapter(ca).cuda().eval()
    net.load_state_dict(torch.load(args.adapter, map_location="cpu", weights_only=True))
    rgb, _ = load_rgba_white(osp.join(args.root, args.object, fr[args.src_view]["file"]))
    x_src = torch.tensor(rgb, device="cuda").permute(2, 0, 1)[None]
    Ks = torch.tensor(np.array(fr[args.src_view].get("K", meta.get("K"))), dtype=torch.float32, device="cuda")
    w_src = torch.tensor(rel(W_all[args.src_view]), dtype=torch.float32, device="cuda")
    e = se2.sample_noise(1, torch.Generator(device="cuda").manual_seed(0))

    @torch.no_grad()
    def generate(W_list):
        tok = se2.encode_tokens(x_src * 2 - 1)
        out = []
        for i in range(0, len(W_list), 8):
            wt = torch.tensor(np.stack([rel(w) for w in W_list[i:i + 8]]), dtype=torch.float32, device="cuda")
            T = wt.shape[0]
            pr = net(tok[None], Ks[None, None], w_src[None, None], Kt[None, None].expand(1, T, 3, 3), wt[None])[0].float()
            z = se2.spherify(pr)
            out.append(se2.to01(se2.decode(se2.rotate(z, e.expand(T, -1, -1), args.alpha), None, args.alpha)))
        return torch.cat(out)

    # 1) our views on the rings -> GS
    W_fit = [orbit_w2c(a, el, 1.5) for el in args.rings for a in np.arange(0, 360, args.az_step)]
    gen = generate(W_fit)
    imgs = gen.permute(0, 2, 3, 1).contiguous()
    w2c_fit = torch.tensor(np.stack(W_fit), dtype=torch.float32, device="cuda")
    xyz, col = visual_hull_points(imgs, w2c_fit, Kt)
    print(f"GS init: {xyz.shape[0]} visual-hull points from {len(W_fit)} generated views", flush=True)
    gs = fit_gs(imgs, w2c_fit, Kt, xyz, col, iters=args.gs_iters, sh_degree=args.sh_degree, lpips_weight=args.gs_lpips)

    @torch.no_grad()
    def render_all(g, W_list):
        return torch.cat([render_gs(g, torch.tensor(np.stack(W_list[i:i + 8]), dtype=torch.float32, device="cuda"), Kt, 256, 256)[0]
                          for i in range(0, len(W_list), 8)]).permute(0, 3, 1, 2).clamp(0, 1)

    @torch.no_grad()
    def project(x01, a):  # SE2 projector D(rotate(F(E(x)), e, a), a) with the shared e
        out = []
        for i in range(0, len(x01), 8):
            z = se2.encode(x01[i:i + 8] * 2 - 1)
            out.append(se2.to01(se2.decode(se2.rotate(z, e.expand(z.shape[0], -1, -1), a), None, a)))
        return torch.cat(out)

    # 2) smooth path: true, ours direct, ours GS
    azs = np.linspace(0, 360, args.frames, endpoint=False)
    W_path = [orbit_w2c(a, args.path_elev, 1.5) for a in azs]
    direct = generate(W_path)
    gsr = render_all(gs, W_path)
    rendered = {"gs": gsr}
    for k, a in enumerate(args.refine_alphas):  # splat <-> SE2 clean-up
        cl = project(render_all(gs, W_fit), a)
        imgs = cl.permute(0, 2, 3, 1).contiguous()
        xyz, col = visual_hull_points(imgs, w2c_fit, Kt)
        gs = fit_gs(imgs, w2c_fit, Kt, xyz, col, iters=args.gs_iters, sh_degree=args.sh_degree, lpips_weight=args.gs_lpips)
        rendered[f"gs_clean{k + 1}_a{a:g}"] = render_all(gs, W_path)
    rend = Renderer()
    sd_mesh = f"{SD_MESHES}/{args.object}/meshes/model.obj"
    if "mesh" in meta and osp.exists(sd_mesh):  # GSO30 evaluation renders (ring32): SyncDreamer mesh + its alignment
        mesh = TexturedMesh(sd_mesh, axis=np.array(meta["mesh"]["axis"]))
    else:  # our GSO train-split renders (object may be "<name>/sd")
        mesh = TexturedMesh(f"{GSO_RAW}/{args.object.split('/')[0]}/meshes/model.obj", axis=np.eye(3))
    gt = torch.stack([rend.render(mesh, K, w, 256, 256)["rgb"].permute(2, 0, 1) for w in W_path])
    met = {}
    for name, x in [("copy_input", x_src.expand_as(gt)), ("direct", direct)] + list(rendered.items()):
        met[name] = {"psnr": float(np.mean([psnr(x[i:i + 1], gt[i:i + 1]).item() for i in range(len(azs))])),
                     "ssim": float(np.mean([ssim(x[i:i + 1], gt[i:i + 1]).item() for i in range(len(azs))])),
                     "lpips": float(np.mean([lpips(x[i:i + 1], gt[i:i + 1]).item() for i in range(len(azs))]))}
    json.dump({"object": args.object, "alpha": args.alpha, "rings": args.rings, "az_step": args.az_step,
               "path_elev": args.path_elev, "sh_degree": args.sh_degree, "gs_iters": args.gs_iters,
               "gs_lpips": args.gs_lpips, "refine_alphas": args.refine_alphas, "n_fit_views": len(W_fit), "n_gaussians": gs.n, "metrics": met},
              open(args.out + ".json", "w"), indent=1)
    last = list(rendered.values())[-1]
    panels = [("input photo", x_src), ("true view", gt), ("ours: direct", direct), ("ours: 3D splat of our views", gsr)]
    if args.refine_alphas:
        panels.append(("ours: splat after SE2 clean-up", last))
    write_panels(args.out + ".mp4", panels)
    from torchvision.utils import save_image
    sel = list(range(0, len(azs), 15))
    save_image(torch.cat([gt[sel], direct[sel], gsr[sel]] + ([last[sel]] if args.refine_alphas else [])), args.out + ".png", nrow=len(sel))
    print("ORBIT_GS", json.dumps({k: {m: round(v, 3) for m, v in d.items()} for k, d in met.items()}))
    print("ORBIT_GS_DONE")


if __name__ == "__main__":
    main()
