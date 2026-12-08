"""
Find, per GSO30 object, the mesh orientation that reproduces SyncDreamer's renders.

For every object the search tries the 24 axis-aligned rotations x yaw (5 deg grid,
then a 0.5 deg refinement around the best yaw) and keeps the rotation with the
highest mean mask IoU against SyncDreamer's own renders (4 views during the search,
all 16 sd16 views for the final score). Needs a CUDA GPU (nvdiffrast).

Usage:
    python -m se3d.data.align_gso30

Output:
    /fs/nexus-scratch/vinayakg/se3d/data/gso30_syncdreamer/alignment.json
    {obj: {"R": 3x3, "yaw": deg, "iou_mean": float, "iou_min": float}}
"""
import argparse
import itertools
import json

import numpy as np
import torch
from PIL import Image

from se3d.data.render_gso import SD_MESHES, SD_RENDERS, protocol_cams
from se3d.geometry.cameras import syncdreamer_K
from se3d.geometry.render_mesh import Renderer, TexturedMesh


def rot24():
    """The 24 proper rotations that map coordinate axes to (signed) axes, as 3x3 arrays."""
    out = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product([1, -1], repeat=3):
            R = np.zeros((3, 3))
            for i, (j, s) in enumerate(zip(perm, signs)):
                R[i, j] = s
            if np.linalg.det(R) > 0:
                out.append(R)
    return out


def yaw(deg):
    """Rotation about +Z by `deg` degrees, 3x3."""
    a = np.deg2rad(deg)
    return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])


def search_rotation(score):
    """Coarse-to-fine orientation search.

    score(R) -> (mean_iou, per_view_ious) for a 3x3 rotation R.
    Returns (R0, y0): the best axis rotation and the best yaw in degrees, so the
    final rotation is yaw(y0) @ R0. Ties keep the first candidate found.
    """
    best = (-1, None)
    for R in rot24():
        for y in range(0, 360, 5):
            s, _ = score(yaw(y) @ R)
            if s > best[0]:
                best = (s, (R, y))
    R0, y0 = best[1]
    for y in np.arange(y0 - 5, y0 + 5.01, 0.5):
        s, _ = score(yaw(y) @ R0)
        if s > best[0]:
            best = (s, (R0, float(y)))
    return best[1]


def main():
    """Search the best orientation of every GSO30 mesh and write alignment.json."""
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    import os

    # Renderer, intrinsics and the 16 sd16 cameras of the SyncDreamer protocol
    rend = Renderer()
    K = syncdreamer_K(256)
    cams = protocol_cams("sd16")
    objs = sorted(os.listdir(SD_RENDERS))
    # Ground-truth masks: alpha > 127 of SyncDreamer's own renders, [16, 256, 256] bool on the GPU per object
    gt = {o: torch.tensor(np.stack([np.array(Image.open(f"{SD_RENDERS}/{o}/{i:03d}.png"))[..., 3] > 127
                                    for i in range(16)]), device="cuda") for o in objs}
    res = {}
    for obj in objs:
        # Load the raw mesh (no axis change, no normalisation); keep the original vertices to rotate from
        base = TexturedMesh(f"{SD_MESHES}/{obj}/meshes/model.obj", axis=np.eye(3), normalize=None)
        v0 = base.v.clone()

        def score(R, views=(0, 4, 8, 12)):
            """Mask IoU of the mesh rotated by R against the GT masks -> (mean IoU, per-view IoU list).

            Only 4 views by default to keep the search fast; the final score uses all 16.
            """
            # rotate, then re-normalise to a unit max bbox side centred at the origin
            v = v0 @ torch.tensor(R, dtype=torch.float32, device="cuda").T
            lo, hi = v.min(0).values, v.max(0).values
            base.v = (v - (lo + hi) / 2) / (hi - lo).max()
            ious = []
            for i in views:
                a = rend.render(base, K, cams[i][2], 256, 256, ssaa=1)["alpha"] > 0.5
                b = gt[obj][i]
                ious.append(((a & b).sum() / (a | b).sum().clamp_min(1)).item())
            return float(np.mean(ious)), ious

        # Search on 4 views, then score the winner on all 16 views
        R0, y0 = search_rotation(score)
        s, ious = score(yaw(y0) @ R0, views=range(16))
        Rf = yaw(y0) @ R0
        res[obj] = {"R": Rf.tolist(), "yaw": y0, "iou_mean": s, "iou_min": float(min(ious))}
        print(f"{obj:15s} yaw {y0:6.1f} IoU mean {s:.3f} min {min(ious):.3f}", flush=True)
    out = "/fs/nexus-scratch/vinayakg/se3d/data/gso30_syncdreamer/alignment.json"
    json.dump(res, open(out, "w"), indent=1)
    print("MEAN IoU", np.mean([r["iou_mean"] for r in res.values()]), "MIN", min(r["iou_min"] for r in res.values()))
    print("ALIGN_DONE")


if __name__ == "__main__":
    main()
