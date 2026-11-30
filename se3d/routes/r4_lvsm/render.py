"""
Video + grid for one R4 model on one DL3DV scene: inputs = frames a and a+gap, targets =
every frame in between (poses normalised over all of them, as LVSM does for its chosen views).
<out>.mp4: input 1 | input 2 | true | ours (SE2 latent -> SE2 decoder) | LVSM pixels (released weights)
<out>.jpg: rows true / ours / LVSM pixels at 8 frames; <out>.json: PSNR / LPIPS for training
frames and held-out frames (index % 8 == 4) separately.
"""
import argparse
import json
import os.path as osp

import torch
from torchvision.utils import save_image

from se3d.eval.gs_video import write_panels
from se3d.eval.metrics import lpips, psnr
from se3d.routes.r4_lvsm.data import DL3DV_ROOT, PREP_ROOT, list_scenes, load_prepped, load_scene, normalise_poses, plucker, prepped_scenes
from se3d.routes.r4_lvsm.model import LVSMSphere, load_lvsm
from se3d.routes.r4_lvsm.train import LVSM_CKPT
from se3d.se2.wrapper import SE2


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_dir", required=True)
    p.add_argument("--weights", default=None, help="default <model_dir>/model_last.pt")
    p.add_argument("--scene", default=None, help="'<bucket>/<id>'; default: the model's first scene")
    p.add_argument("--start", type=int, default=None, help="first input frame; default: centred window")
    p.add_argument("--gap", type=int, default=60)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    cfg = json.load(open(osp.join(args.model_dir, "config.json")))["args"]
    if cfg.get("data", "local") == "local":
        sid = args.scene or (cfg["scene_ids"] or list_scenes()[:1])[0]
        sc = load_scene(osp.join(DL3DV_ROOT, sid))
    else:
        sid = args.scene or (cfg["scene_ids"] or prepped_scenes(1))[0]
        sc = load_prepped(osp.join(PREP_ROOT, sid), stride=cfg.get("frame_stride", 1))
    gap = args.gap // cfg.get("frame_stride", 1)  # --gap is in original frames; indices below are in the model's (strided) frames
    a = args.start if args.start is not None else (len(sc["c2w"]) - gap) // 2
    b = a + gap
    idx = [a, b] + list(range(a + 1, b))
    c2w = normalise_poses(sc["c2w"][idx])
    x = (sc["images"][idx].float() / 255.0).cuda()
    r = plucker(c2w, sc["K"][idx]).cuda()
    lvsm = load_lvsm(LVSMSphere(), LVSM_CKPT).cuda().eval()  # untouched LVSM: its pixel head only fits its own body
    net = LVSMSphere()
    net.load_state_dict(torch.load(args.weights or osp.join(args.model_dir, "model_last.pt"), map_location="cpu", weights_only=True))
    net = net.cuda().eval()
    se2 = SE2("large-fdlite-256")
    ours, pix = [], []
    for i in range(2, len(idx), 8):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = net(x[None, :2], r[None, :2], r[None, i:i + 8])[0].float()
            pix.append(lvsm.render_pixels(x[None, :2], r[None, :2], r[None, i:i + 8])[0].float().clamp(0, 1))
        ours.append(se2.to01(se2.decode(se2.spherify(z))))
    ours, pix, gt = torch.cat(ours), torch.cat(pix), x[2:]
    order = torch.tensor(idx[2:]).argsort()  # frames a+1 .. b-1 in time order
    ours, pix, gt, frames = ours[order], pix[order], gt[order], torch.tensor(idx[2:])[order]
    held = frames % 8 == 4
    res = {}
    for name, xh in (("ours", ours), ("lvsm_pixels", pix)):
        ps, lp = psnr(xh, gt).flatten().cpu(), lpips(xh, gt).flatten().cpu()
        res[name] = {"train_frames": {"psnr": ps[~held].mean().item(), "lpips": lp[~held].mean().item()},
                     "heldout_frames": {"psnr": ps[held].mean().item(), "lpips": lp[held].mean().item()}}
    json.dump({"scene": sid, "inputs": [a, b], "metrics": res}, open(args.out + ".json", "w"), indent=1)
    write_panels(args.out + ".mp4", [("input view 1", x[:1]), ("input view 2", x[1:2]), ("true view", gt), ("ours: SE2 latent -> SE2 decoder", ours),
                                     ("LVSM pixels (released)", pix)], fps=8)
    sel = torch.linspace(0, len(gt) - 1, 8).long()
    save_image(torch.cat([gt[sel], ours[sel], pix[sel]]), args.out + ".jpg", nrow=8)
    print("R4_RENDER", json.dumps(res))


if __name__ == "__main__":
    main()
