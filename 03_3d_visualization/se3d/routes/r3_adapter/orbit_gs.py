"""
One photo -> many generated views -> 3D Gaussian splat -> smooth 360-degree video, scored
against renders of the true GSO mesh (frozen SE2 encoder / decoder + camera adapter).
This is the script that produced the held-out GSO results in the package README.

What it does
    1. The adapter predicts views of the object on elevation rings (--rings, default 0/20/40 deg)
       x azimuth every --az_step deg (radius 1.5, SyncDreamer intrinsics), decoded at --alpha.
    2. A Gaussian splat is fitted to these generated views only (initialised from their
       visual hull; no ground truth is used).
    3. Along a smooth path (--frames cameras over 360 deg at --path_elev, between the rings so
       the splat is tested away from its training views) we render: the adapter's direct
       prediction ("direct"), the splat ("gs"), and the input photo as a baseline
       ("copy_input"). Optional --refine_alphas: render splat -> SE2 projector -> refit rounds.
    Cameras are normalised exactly like training (--cam_norm from the checkpoint's config.json).

Usage (the evaluation setting of the README results)
    python -m se3d.routes.r3_adapter.orbit_gs --root /fs/nexus-scratch/vinayakg/se3d/data/gso_renders/ring32_gso300 \
        --object <gso_name> --adapter /fs/nexus-scratch/vinayakg/se3d/ckpt/BEST_adapter60M_s2/adapter_best.pt \
        --sh_degree 0 --rings -5 10 25 40 55 --az_step 5 --gs_iters 6000 --gs_lpips 0.2 --out <prefix>
    Needs one CUDA GPU, gsplat, the SE2 weights and the GSO meshes.

Outputs
    <prefix>.mp4 : input | true view | ours direct | ours splat [| splat after clean-up]
    <prefix>.json: settings + "metrics": {copy_input, direct, gs, ...: {psnr, ssim, lpips}} over the path
    <prefix>.png : every 15th path frame, rows true / direct / splat [/ clean-up].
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
from se3d.routes.r3_adapter.model import build_adapter, load_train_args
from se3d.routes.r3_adapter.orbit import predict_views, to_source_frame
from se3d.se2.wrapper import SE2

RADIUS = 1.5  # orbit radius of all generated / evaluated cameras (SyncDreamer framing)


def ring_cameras(rings, az_step):
    """w2c list for the splat-fitting views: every elevation in `rings` x azimuth 0, az_step, ... < 360."""
    return [orbit_w2c(a, el, RADIUS) for el in rings for a in np.arange(0, 360, az_step)]


def path_cameras(frames, elev):
    """(azimuths, w2c list) of the smooth video path: `frames` cameras evenly over 360 deg at `elev`."""
    azs = np.linspace(0, 360, frames, endpoint=False)
    return azs, [orbit_w2c(a, elev, RADIUS) for a in azs]


def gt_mesh_source(meta, obj, sd_meshes=SD_MESHES, gso_raw=GSO_RAW):
    """(mesh path, 3x3 axis) of the ground-truth mesh for an object.

    GSO30 evaluation renders (cameras.json has "mesh" and a SyncDreamer mesh exists) use that
    mesh with its stored alignment; everything else uses the raw GSO mesh (object names may be
    "<name>/sd" or "<name>/sv" for the GSO training renders)."""
    sd_mesh = f"{sd_meshes}/{obj}/meshes/model.obj"
    if "mesh" in meta and osp.exists(sd_mesh):
        return sd_mesh, np.array(meta["mesh"]["axis"])
    return f"{gso_raw}/{obj.split('/')[0]}/meshes/model.obj", np.eye(3)


def path_metrics(x, gt):
    """Mean per-frame PSNR / SSIM / LPIPS of frames x [N,3,H,W] against gt [N,3,H,W] (in [0,1])."""
    n = gt.shape[0]
    return {"psnr": float(np.mean([psnr(x[i:i + 1], gt[i:i + 1]).item() for i in range(n)])),
            "ssim": float(np.mean([ssim(x[i:i + 1], gt[i:i + 1]).item() for i in range(n)])),
            "lpips": float(np.mean([lpips(x[i:i + 1], gt[i:i + 1]).item() for i in range(n)]))}


@torch.no_grad()
def render_views(gs, W_list, K, size=256, chunk=8):
    """Render a splat from a list of w2c matrices -> [N,3,size,size] in [0,1]."""
    dev = K.device
    return torch.cat([render_gs(gs, torch.tensor(np.stack(W_list[i:i + chunk]), dtype=torch.float32, device=dev), K, size, size)[0]
                      for i in range(0, len(W_list), chunk)]).permute(0, 3, 1, 2).clamp(0, 1)


@torch.no_grad()
def se2_project(se2, x01, e, a, chunk=8):
    """SE2 projector D(rotate(F(E(x)), e, a), a) with a shared noise point e; x01 [N,3,H,W] in [0,1]."""
    out = []
    for i in range(0, len(x01), chunk):
        z = se2.encode(x01[i:i + chunk] * 2 - 1)
        out.append(se2.to01(se2.decode(se2.rotate(z, e.expand(z.shape[0], -1, -1), a), None, a)))
    return torch.cat(out)


def build_parser():
    """Command-line options of the splat orbit renderer."""
    p = argparse.ArgumentParser(description="One photo -> generated views -> Gaussian splat -> 360 video.")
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
    return p


def main():
    """One photo -> views on 5 rings -> 3D Gaussian splat -> smooth 360-degree path; score direct and splat views vs the true mesh."""
    args = build_parser().parse_args()
    meta = json.load(open(osp.join(args.root, args.object, "cameras.json")))
    fr = meta["frames"]
    W_all = np.stack([np.array(f["w2c"], dtype=np.float64) for f in fr])
    T0 = np.linalg.inv(W_all[args.src_view])
    ca = load_train_args(args.adapter)
    s = camera_scale(W_all[args.src_view], W_all, ca.get("cam_norm", "all_views"))  # same normalisation as training

    K = syncdreamer_K(256)
    Kt = torch.tensor(K, dtype=torch.float32, device="cuda")
    se2 = SE2("large-fdlite-256")
    net = build_adapter(ca).cuda().eval()
    net.load_state_dict(torch.load(args.adapter, map_location="cpu", weights_only=True))
    rgb, _ = load_rgba_white(osp.join(args.root, args.object, fr[args.src_view]["file"]))
    x_src = torch.tensor(rgb, device="cuda").permute(2, 0, 1)[None]
    Ks = torch.tensor(np.array(fr[args.src_view].get("K", meta.get("K"))), dtype=torch.float32, device="cuda")
    w_src = torch.tensor(to_source_frame(W_all[args.src_view], T0, s), dtype=torch.float32, device="cuda")
    e = se2.sample_noise(1, torch.Generator(device="cuda").manual_seed(0))

    @torch.no_grad()
    def generate(W_list):
        """Predict the views of cameras W_list from the one input photo -> [N, 3, 256, 256] in [0, 1]."""
        tok = se2.encode_tokens(x_src * 2 - 1)
        w_tgt = torch.tensor(np.stack([to_source_frame(w, T0, s) for w in W_list]), dtype=torch.float32, device="cuda")
        return predict_views(se2, net, tok, Ks, w_src, Kt, w_tgt, e, args.alpha)

    # 1) our views on the rings -> GS
    W_fit = ring_cameras(args.rings, args.az_step)
    gen = generate(W_fit)
    imgs = gen.permute(0, 2, 3, 1).contiguous()
    w2c_fit = torch.tensor(np.stack(W_fit), dtype=torch.float32, device="cuda")
    xyz, col = visual_hull_points(imgs, w2c_fit, Kt)
    print(f"GS init: {xyz.shape[0]} visual-hull points from {len(W_fit)} generated views", flush=True)
    gs = fit_gs(imgs, w2c_fit, Kt, xyz, col, iters=args.gs_iters, sh_degree=args.sh_degree, lpips_weight=args.gs_lpips)

    # 2) smooth path: true, ours direct, ours GS
    azs, W_path = path_cameras(args.frames, args.path_elev)
    direct = generate(W_path)
    gsr = render_views(gs, W_path, Kt)
    rendered = {"gs": gsr}
    for k, a in enumerate(args.refine_alphas):  # splat <-> SE2 clean-up
        cl = se2_project(se2, render_views(gs, W_fit, Kt), e, a)
        imgs = cl.permute(0, 2, 3, 1).contiguous()
        xyz, col = visual_hull_points(imgs, w2c_fit, Kt)
        gs = fit_gs(imgs, w2c_fit, Kt, xyz, col, iters=args.gs_iters, sh_degree=args.sh_degree, lpips_weight=args.gs_lpips)
        rendered[f"gs_clean{k + 1}_a{a:g}"] = render_views(gs, W_path, Kt)
    # ground truth: render the true mesh along the same path, then score every row
    rend = Renderer()
    mesh_path, axis = gt_mesh_source(meta, args.object)
    mesh = TexturedMesh(mesh_path, axis=axis)
    gt = torch.stack([rend.render(mesh, K, w, 256, 256)["rgb"].permute(2, 0, 1) for w in W_path])
    met = {name: path_metrics(x, gt) for name, x in [("copy_input", x_src.expand_as(gt)), ("direct", direct)] + list(rendered.items())}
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
