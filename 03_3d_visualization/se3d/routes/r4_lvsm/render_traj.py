"""
Render NEW camera trajectories for a DL3DV scene from 2 input views with an R4 model (optionally with its jointly
fine-tuned SE2 decoder). Camera normalisation is computed exactly as in training / evaluation (inputs + the frames between
them, LVSM preprocess_poses) and then applied to the new cameras. Trajectories (sizes relative to the input baseline B):
  path    : along the input camera path, extrapolated 25% past both inputs
  pan     : sideways (camera right) -0.5B .. +0.5B, fixed orientation
  dolly   : forward / back along the view direction -0.4B .. +0.4B
  orbit   : yaw -15 .. +15 deg around a point 2B in front of the middle camera
  spiral  : circle of radius 0.3B in the image plane + forward 0.3B, always looking at the point 2B ahead

Usage (one GPU):

    python -m se3d.routes.r4_lvsm.render_traj --run <run dir with model_last.pt [+ decoder_last.pt]> \
        --scenes <bucket>/<id> [...] --out <dir> [--gap 60] [--frames 48] [--frame_stride 2]

Inputs: prepared scenes under data.PREP_ROOT; inputs are 2 frames --gap (strided) frames apart around the scene's middle.
Output per scene k: <out>/<k>_traj.mp4 (input 1 | input 2 | one panel per trajectory) + <out>/<k>.json.
The camera helpers (norm_transform, apply, slerp_R, look_at, trajectories) are pure torch and work on CPU.
"""
import argparse
import json
import math
import os
import os.path as osp

import torch
import torch.nn.functional as F


def norm_transform(ref, scale_factor=1.35):
    """Same maths as data.normalise_poses, returned as (inverse avg pose [4,4] float64, scale) so it can be applied
    to other cameras with `apply`. ref: c2w [V,4,4] of the cameras that define the normalisation."""
    ref = ref.double()
    fwd = F.normalize(ref[:, :3, 2].mean(0), dim=-1)
    down = ref[:, :3, 1].mean(0)
    right = F.normalize(torch.cross(down, fwd, dim=-1), dim=-1)
    down = F.normalize(torch.cross(fwd, right, dim=-1), dim=-1)
    avg = torch.eye(4, dtype=ref.dtype)
    avg[:3, :3] = torch.stack([right, down, fwd], -1)
    avg[:3, 3] = ref[:, :3, 3].mean(0)
    inv = torch.linalg.inv(avg)
    t = (inv @ ref)[:, :3, 3]
    return inv, scale_factor * t.abs().max().clamp_min(1e-8)


def apply(inv, s, c2w):
    """Apply a normalisation from `norm_transform` to cameras c2w [V,4,4] -> float32 [V,4,4]."""
    out = inv @ c2w.double()
    out[:, :3, 3] /= s
    return out.float()


def slerp_R(R0, R1, u):
    """Geodesic interpolation between rotations [3,3]: u = 0 -> R0, u = 1 -> R1 (u outside [0, 1] extrapolates)."""
    w = _log_so3(R1 @ R0.T)
    return _exp_so3(u * w) @ R0


def _log_so3(R):
    """Rotation matrix [3,3] -> axis-angle vector [3] (angle in radians, valid below pi)."""
    c = ((R.trace() - 1) / 2).clamp(-1, 1); th = torch.arccos(c)
    if th < 1e-6:
        return torch.zeros(3, dtype=R.dtype)
    return th / (2 * torch.sin(th)) * torch.stack([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])


def _exp_so3(w):
    """Axis-angle vector [3] -> rotation matrix [3,3] (Rodrigues)."""
    th = w.norm()
    if th < 1e-9:
        return torch.eye(3, dtype=w.dtype)
    k = w / th; K = torch.tensor([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]], dtype=w.dtype)
    return torch.eye(3, dtype=w.dtype) + torch.sin(th) * K + (1 - torch.cos(th)) * K @ K


def look_at(pos, target, down):
    """OpenCV camera (x right, y down, z forward) at pos looking at target; down = world down direction -> c2w [4,4]."""
    z = F.normalize(target - pos, dim=0); x = F.normalize(torch.cross(down, z, dim=0), dim=0); y = torch.cross(z, x, dim=0)
    M = torch.eye(4, dtype=pos.dtype); M[:3, :3] = torch.stack([x, y, z], 1); M[:3, 3] = pos
    return M


def trajectories(ca, cb, T):
    """ca, cb: normalised input c2w [4,4] (OpenCV: x right, y down, z forward) -> dict name -> [T,4,4] float32.

    Keys (in this order): path, pan, dolly, orbit, spiral. Sizes are relative to the input baseline B = |cb - ca|;
    pan / dolly / orbit go 0 -> +1 -> 0 -> -1 -> 0 around the middle camera (slerp of the two inputs)."""
    ca, cb = ca.double(), cb.double()
    B = (cb[:3, 3] - ca[:3, 3]).norm().item()
    mid = torch.eye(4, dtype=torch.float64); mid[:3, :3] = slerp_R(ca[:3, :3], cb[:3, :3], 0.5); mid[:3, 3] = (ca[:3, 3] + cb[:3, 3]) / 2
    R, p = mid[:3, :3], mid[:3, 3]; right, down, fwd = R[:, 0], R[:, 1], R[:, 2]
    tri = lambda: [math.sin(2 * math.pi * i / T) for i in range(T)]  # 0 -> +1 -> 0 -> -1 -> 0
    out = {}
    us = torch.linspace(-0.25, 1.25, T, dtype=torch.float64)  # 0 = input 1, 1 = input 2
    out["path"] = torch.stack([_pose(slerp_R(ca[:3, :3], cb[:3, :3], float(u)), (1 - u) * ca[:3, 3] + u * cb[:3, 3]) for u in us])
    out["pan"] = torch.stack([_pose(R, p + 0.5 * B * s * right) for s in tri()])
    out["dolly"] = torch.stack([_pose(R, p + 0.4 * B * s * fwd) for s in tri()])
    assert torch.allclose(look_at(p, p + fwd, down)[:3, :3], R, atol=1e-6), "look_at convention"
    tgt = p + 2 * B * fwd  # look-at point of orbit and spiral
    out["orbit"] = torch.stack([look_at(tgt + _exp_so3(-down * math.radians(15) * s) @ (p - tgt), tgt, down) for s in tri()])
    out["spiral"] = torch.stack([look_at(p + 0.3 * B * (math.cos(2 * math.pi * i / T) * right + math.sin(2 * math.pi * i / T) * down)
                                         + 0.3 * B * (0.5 - 0.5 * math.cos(2 * math.pi * i / T)) * fwd, tgt, down) for i in range(T)])
    return {k: v.float() for k, v in out.items()}


def _pose(R, t):
    """Rotation [3,3] + translation [3] -> c2w [4,4]."""
    M = torch.eye(4, dtype=R.dtype); M[:3, :3] = R; M[:3, 3] = t
    return M


def reference_frames(N, gap):
    """-> (ia, ib, ref_idx) for an N-frame scene: inputs ia, ib about `gap` frames apart around the middle, and
    ref_idx = inputs + 6 evenly spaced frames between them (the views that define the camera normalisation, as in evaluation)."""
    ia = max(0, N // 2 - gap // 2); ib = min(N - 1, ia + gap)
    return ia, ib, [ia, ib] + [int(round(ia + (ib - ia) * j / 7)) for j in range(1, 7)]


def build_parser():
    """Command-line options of the trajectory renderer."""
    p = argparse.ArgumentParser(description="Render new camera trajectories from 2 input views with an R4 model.")
    p.add_argument("--run", required=True); p.add_argument("--scenes", nargs="+", required=True); p.add_argument("--out", required=True)
    p.add_argument("--gap", type=int, default=60); p.add_argument("--frames", type=int, default=48); p.add_argument("--frame_stride", type=int, default=2)
    return p


def main():
    """Render 5 new camera paths (path, pan, dolly, orbit, spiral) for each scene from its 2 input views."""
    a = build_parser().parse_args()
    # heavy imports here: the camera helpers above stay importable without the SE2 / video stack
    from se3d.eval.gs_video import write_panels
    from se3d.routes.r4_lvsm.data import PREP_ROOT, frames, load_prepped, normalise_poses, plucker
    from se3d.routes.r4_lvsm.model import LVSMSphere
    from se3d.se2.wrapper import SE2
    os.makedirs(a.out, exist_ok=True)
    se2 = SE2("large-fdlite-256")
    dp = osp.join(a.run, "decoder_last.pt")
    if osp.exists(dp):  # jointly fine-tuned SE2 decoder (train.py --train_decoder), stored in bf16
        se2.model.decoder.load_state_dict({k: v.float() for k, v in torch.load(dp, map_location="cpu", weights_only=True).items()})
    net = LVSMSphere(); net.load_state_dict(torch.load(osp.join(a.run, "model_last.pt"), map_location="cpu", weights_only=True)); net = net.cuda().eval()
    for k, sid in enumerate(a.scenes):
        sc = load_prepped(osp.join(PREP_ROOT, sid), preload=False, stride=a.frame_stride)
        # pick the 2 input frames and normalise cameras exactly like training (checked by the assert below)
        ia, ib, ref_idx = reference_frames(len(sc["c2w"]), a.gap)
        inv, s = norm_transform(sc["c2w"][ref_idx])
        cin = apply(inv, s, sc["c2w"][[ia, ib]])
        assert torch.allclose(cin, normalise_poses(sc["c2w"][ref_idx])[:2], atol=1e-4), "normalisation mismatch"
        x = frames(sc, [ia, ib]).float().cuda()[None] / 255.0
        K = sc["K"][[ia]]
        rin = plucker(cin, K.expand(2, 4))[None].cuda()
        panels = [("input view 1", x[0, :1].expand(a.frames, -1, -1, -1).cpu()), ("input view 2", x[0, 1:].expand(a.frames, -1, -1, -1).cpu())]
        # one video panel per camera path; every frame is a new view predicted from the same 2 inputs
        for name, traj in trajectories(cin[0], cin[1], a.frames).items():
            imgs = []
            with torch.no_grad():
                for i in range(0, a.frames, 8):  # 8 new views per forward pass
                    c = traj[i:i + 8]; rt = plucker(c, K.expand(len(c), 4))[None].cuda()
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        z = net(x, rin, rt)[0].float()
                    imgs.append(se2.to01(se2.decode(se2.spherify(z))).clamp(0, 1).cpu())
            panels.append((name, torch.cat(imgs)))
        write_panels(osp.join(a.out, f"{k:02d}_traj.mp4"), panels, fps=12)
        json.dump({"scene": sid, "inputs": [ia, ib], "trajectories": [n for n, _ in panels[2:]], "run": a.run}, open(osp.join(a.out, f"{k:02d}.json"), "w"))
        print(f"scene {k} {sid} inputs {ia},{ib} done", flush=True)
    print("TRAJ_DONE", a.out, flush=True)


if __name__ == "__main__":
    main()
