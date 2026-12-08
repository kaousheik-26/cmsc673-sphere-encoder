"""
One photo -> 24-view orbit with a camera adapter (frozen SE2 encoder / decoder), scored
against renders of the true GSO mesh.

What it does
    Source = view --src_view of the object's render set. Targets = 24 cameras around the
    object (azimuth every 15 deg, elevation --elev, radius 1.5, SyncDreamer intrinsics),
    expressed relative to the source and scaled exactly like training (--cam_norm of the
    checkpoint's config.json: "all_views" or "src_dist", see data.camera_scale). Each target
    is decoded at angle --alpha toward a fixed noise point. Ground truth is rendered from the
    raw GSO mesh. orbit_gs.py adds the 3D Gaussian splat and made the reported results.

Usage
    python -m se3d.routes.r3_adapter.orbit --root <renders> --object <gso_name> \
        --adapter <run>/adapter_best.pt --out <prefix> [--alpha 10] [--elev 20] [--src_view 0]
    Needs one CUDA GPU, the SE2 weights and the raw GSO meshes (se3d.data.render_gso.GSO_RAW).

Outputs
    <prefix>.json (per-view and mean PSNR / SSIM / LPIPS), <prefix>.mp4 (true view | ours),
    <prefix>.png (every 3rd view: true row, ours row).
    `predict_views` and `to_source_frame` are also used by orbit_gs.py.
"""
import argparse
import json
import os.path as osp

import numpy as np
import torch

from se3d.data.render_gso import GSO_RAW
from se3d.eval.metrics import lpips, psnr, ssim
from se3d.geometry.cameras import orbit_w2c, syncdreamer_K
from se3d.geometry.render_mesh import Renderer, TexturedMesh
from se3d.routes.r3_adapter.data import camera_scale, load_rgba_white
from se3d.routes.r3_adapter.model import build_adapter, load_train_args
from se3d.se2.wrapper import SE2


def to_source_frame(w2c, T0, scale):
    """World-to-camera matrix re-expressed relative to the source camera (T0 = inv(w2c_src)),
    with its translation multiplied by `scale` (the training normalisation)."""
    r = (w2c @ T0).copy()
    r[:3, 3] *= scale
    return r


@torch.no_grad()
def predict_views(se2, net, tok, K_src, w_src, K_tgt, w_tgt, e, alpha, chunk=8):
    """Images of the object from many target cameras, predicted from ONE source view.

    Args:
        se2: SE2 wrapper.  net: adapter.  tok [1,256,384]: source tokens (SE2.encode_tokens).
        K_src [3,3], w_src [4,4]: source camera.  K_tgt [3,3]: intrinsics shared by all targets.
        w_tgt [N,4,4]: target cameras (already in the source frame).  e [1,256,384]: noise point.
        alpha: decoding angle in degrees.
        chunk: target views per adapter call. The target views of one call attend to each
            other, so the output depends on the chunk size; keep 8 to reproduce our results.
    Returns:
        [N,3,H,W] images in [0,1].
    """
    out = []
    for i in range(0, len(w_tgt), chunk):
        wt = w_tgt[i:i + chunk]
        T = wt.shape[0]
        pr = net(tok[None], K_src[None, None], w_src[None, None], K_tgt[None, None].expand(1, T, 3, 3), wt[None])[0].float()
        z = se2.spherify(pr)
        out.append(se2.to01(se2.decode(se2.rotate(z, e.expand(T, -1, -1), alpha), None, alpha)))
    return torch.cat(out)


def side_by_side_frame(gt, pred, size=256):
    """One video frame: true view (left) and prediction (right) with captions.
    gt, pred: [3,size,size] in [0,1]. Returns uint8 [size + 28, 2 * size + 8, 3]."""
    from PIL import Image, ImageDraw

    F = Image.new("RGB", (2 * size + 8, size + 28), "white")
    d = ImageDraw.Draw(F)
    F.paste(Image.fromarray((gt.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)), (0, 28))
    F.paste(Image.fromarray((pred.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)), (size + 8, 28))
    d.text((6, 8), "true view", fill=(30, 30, 30))
    d.text((size + 14, 8), "SE2 + camera adapter (from 1 photo)", fill=(30, 30, 30))
    return np.array(F)


def build_parser():
    """Command-line options of the orbit renderer."""
    p = argparse.ArgumentParser(description="One photo -> 24-view orbit with the camera adapter.")
    p.add_argument("--root", default="/fs/nexus-scratch/vinayakg/se3d/data/overfit")
    p.add_argument("--object", required=True)
    p.add_argument("--adapter", required=True)
    p.add_argument("--alpha", type=float, default=10.0)
    p.add_argument("--elev", type=float, default=20.0)
    p.add_argument("--src_view", type=int, default=0)
    p.add_argument("--out", required=True)
    return p


def main():
    """One photo -> 24 views around the object; score them against renders of the true mesh and write a video."""
    args = build_parser().parse_args()
    meta = json.load(open(osp.join(args.root, args.object, "cameras.json")))
    fr = meta["frames"]
    W_all = np.stack([np.array(f["w2c"], dtype=np.float64) for f in fr])
    T0 = np.linalg.inv(W_all[args.src_view])
    ca = load_train_args(args.adapter)
    s = camera_scale(W_all[args.src_view], W_all, ca.get("cam_norm", "all_views"))  # same normalisation as training

    # 24 target cameras around the object (every 15 deg) at elevation --elev, radius 1.5
    K = syncdreamer_K(256)
    azs = np.arange(0, 360, 15.0)
    W_t = [orbit_w2c(a, args.elev, 1.5) for a in azs]
    se2 = SE2("large-fdlite-256")
    net = build_adapter(ca).cuda().eval()
    net.load_state_dict(torch.load(args.adapter, map_location="cpu", weights_only=True))
    rgb, _ = load_rgba_white(osp.join(args.root, args.object, fr[args.src_view]["file"]))
    x_src = torch.tensor(rgb, device="cuda").permute(2, 0, 1)[None]
    Kt = torch.tensor(K, dtype=torch.float32, device="cuda")
    with torch.no_grad():
        tok = se2.encode_tokens(x_src * 2 - 1)
        Ks = torch.tensor(np.array(fr[args.src_view].get("K", meta.get("K"))), dtype=torch.float32, device="cuda")
        w_src = torch.tensor(to_source_frame(W_all[args.src_view], T0, s), dtype=torch.float32, device="cuda")
        w_tgt = torch.tensor(np.stack([to_source_frame(w, T0, s) for w in W_t]), dtype=torch.float32, device="cuda")
        e = se2.sample_noise(1, torch.Generator(device="cuda").manual_seed(0))
        pred = predict_views(se2, net, tok, Ks, w_src, Kt, w_tgt, e, args.alpha)
    # ground truth: render the true GSO mesh from the same cameras
    rend = Renderer()
    mesh = TexturedMesh(f"{GSO_RAW}/{args.object}/meshes/model.obj", axis=np.eye(3))
    gt = torch.stack([rend.render(mesh, K, w, 256, 256)["rgb"].permute(2, 0, 1) for w in W_t])
    per = [{"az": float(a), "psnr": psnr(pred[i:i + 1], gt[i:i + 1]).item(), "ssim": ssim(pred[i:i + 1], gt[i:i + 1]).item(),
            "lpips": lpips(pred[i:i + 1], gt[i:i + 1]).item()} for i, a in enumerate(azs)]
    summ = {k: float(np.mean([r[k] for r in per])) for k in ("psnr", "ssim", "lpips")}
    json.dump({"object": args.object, "alpha": args.alpha, "elev": args.elev, "summary": summ, "per_view": per},
              open(args.out + ".json", "w"), indent=1)
    import imageio.v2 as iio
    w = iio.get_writer(args.out + ".mp4", fps=6, codec="libx264", quality=8, macro_block_size=2, pixelformat="yuv420p")
    for i in range(len(azs)):
        w.append_data(side_by_side_frame(gt[i], pred[i]))
    w.close()
    from torchvision.utils import save_image
    save_image(torch.cat([gt[::3], pred[::3]]), args.out + ".png", nrow=len(azs[::3]))
    print("ORBIT", json.dumps({k: round(v, 3) for k, v in summ.items()}))
    print("ORBIT_DONE")


if __name__ == "__main__":
    main()
