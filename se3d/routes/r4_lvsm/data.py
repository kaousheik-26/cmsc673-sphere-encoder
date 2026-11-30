"""
DL3DV scenes for R4, prepared exactly like LVSM's scene loader.

DL3DV traps (all silent if missed): frames live in images_8/ although transforms.json says
images/; transforms.json intrinsics are full resolution (divide by 8); c2w is OpenGL
(+y up, -z forward) and LVSM's rays are OpenCV, so c2w_cv = c2w_gl @ diag(1,-1,-1,1);
poses are raw COLMAP scale.
LVSM preprocessing: resize to height 256 (width rounded to the 8 px patch), centre square
crop, and per sample (inputs + targets together) move the world to the mean camera and
scale by 1.35 * max |camera centre|. Rays: Plucker [o x d, d] per pixel.
View sampling (LVSM-style): 2 input frames `gap` apart, targets between them.
Held-out frames (index % holdout_every == holdout_every // 2) are never inputs or training
targets; split="heldout" draws targets only from them.
"""
import json
import os
import os.path as osp
import random

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset

DL3DV_ROOT = "/fs/nexus-projects/genwildsplat/DL3DV-10K/DL3DV-10K-Subset"
OPENGL_TO_OPENCV = np.diag([1.0, -1.0, -1.0, 1.0])


def list_scenes(root=DL3DV_ROOT):
    """sorted '<bucket>/<scene_id>' for every scene with transforms.json."""
    return sorted(f"{b}/{s}" for b in os.listdir(root) for s in os.listdir(osp.join(root, b))
                  if osp.exists(osp.join(root, b, s, "transforms.json")))


def load_scene(sdir, size=256, patch=8, downscale=8):
    """-> {"images": uint8 [N,3,size,size], "K": float [N,4] fx fy cx cy, "c2w": float64 [N,4,4] OpenCV}."""
    meta = json.load(open(osp.join(sdir, "transforms.json")))
    K0 = np.array([meta["fl_x"], meta["fl_y"], meta["cx"], meta["cy"]], dtype=np.float64) / downscale
    imgs, c2w = [], []
    for fr in meta["frames"]:
        im = Image.open(osp.join(sdir, f"images_{downscale}", osp.basename(fr["file_path"]))).convert("RGB")
        w0, h0 = im.size
        rw = int(round(size / h0 * w0 / patch) * patch)
        im = im.resize((rw, size), resample=Image.LANCZOS)
        s0 = (rw - size) // 2
        imgs.append(torch.from_numpy(np.array(im.crop((s0, 0, s0 + size, size)))).permute(2, 0, 1))
        c2w.append(np.asarray(fr["transform_matrix"], dtype=np.float64) @ OPENGL_TO_OPENCV)
    K = K0 * (rw / w0, size / h0, rw / w0, size / h0)
    K[2] -= s0  # height is resized to `size` exactly; only the width is cropped
    return {"images": torch.stack(imgs), "K": torch.tensor(K, dtype=torch.float32).expand(len(imgs), 4).clone(),
            "c2w": torch.tensor(np.stack(c2w))}


PREP_ROOT = "/fs/nexus-projects/genwildsplat/vinayakg/se3d/dl3dv256"


def prepped_scenes(n, root=PREP_ROOT):
    """The first n scenes of the fixed order (se3d/data/prep_dl3dv.py) that are complete on disk."""
    order = open(osp.join(root, "scenes.txt")).read().split()[:n]
    return [s for s in order if osp.exists(osp.join(root, s, "cams.json"))]


def read_frames(files):
    return torch.stack([torch.from_numpy(np.array(Image.open(f).convert("RGB"))).permute(2, 0, 1) for f in files])


def load_prepped(sdir, preload=True, stride=1):
    """256x256 scene written by se3d/data/prep_dl3dv.py (already cropped, OpenCV c2w).
    stride: frame spacing to use, in original frames (a scene stored at stride 2 serves stride 2 as is).
    preload=False keeps only file names; frames are read per sample."""
    c = json.load(open(osp.join(sdir, "cams.json")))
    k = stride // c.get("stride", 1)
    assert k >= 1 and stride % c.get("stride", 1) == 0, f"{sdir} is stored at stride {c.get('stride')}; frame stride {stride} is not a multiple"
    files = [osp.join(sdir, f"{i:05d}.jpg") for i in range(len(c["c2w"]))][::k]
    sc = {"files": files, "K": torch.tensor(c["K"], dtype=torch.float32).expand(len(files), 4).clone(),
          "c2w": torch.tensor(c["c2w"], dtype=torch.float64)[::k]}
    if preload:
        sc["images"] = read_frames(files)
    return sc


def frames(sc, idx):
    """uint8 [V,3,H,W] for frame indices idx."""
    return sc["images"][idx] if "images" in sc else read_frames([sc["files"][i] for i in idx])


def normalise_poses(c2w, scale_factor=1.35):
    """LVSM dataset_scene.preprocess_poses: mean-camera frame, scale 1.35 * max |centre|. c2w [V,4,4]."""
    c2w = c2w.double()
    fwd = F.normalize(c2w[:, :3, 2].mean(0), dim=-1)
    down = c2w[:, :3, 1].mean(0)
    right = F.normalize(torch.cross(down, fwd, dim=-1), dim=-1)
    down = F.normalize(torch.cross(fwd, right, dim=-1), dim=-1)
    avg = torch.eye(4, dtype=c2w.dtype)
    avg[:3, :3] = torch.stack([right, down, fwd], -1)
    avg[:3, 3] = c2w[:, :3, 3].mean(0)
    out = torch.linalg.inv(avg) @ c2w
    out[:, :3, 3] /= scale_factor * out[:, :3, 3].abs().max().clamp_min(1e-8)
    return out.float()


def plucker(c2w, K, size=256):
    """c2w [V,4,4] OpenCV, K [V,4] -> rays [V,6,size,size] = [o x d, d] (LVSM default_plucker)."""
    y, x = torch.meshgrid(torch.arange(size, dtype=torch.float32), torch.arange(size, dtype=torch.float32), indexing="ij")
    d = torch.stack([(x[None] + 0.5 - K[:, 2, None, None]) / K[:, 0, None, None],
                     (y[None] + 0.5 - K[:, 3, None, None]) / K[:, 1, None, None],
                     torch.ones(len(K), size, size)], -1)  # [V,H,W,3] camera frame
    d = F.normalize(torch.einsum("vij,vhwj->vhwi", c2w[:, :3, :3], d), dim=-1)
    o = c2w[:, None, None, :3, 3].expand_as(d)
    return torch.cat([torch.cross(o, d, dim=-1), d], -1).permute(0, 3, 1, 2).contiguous()


class SceneViews(Dataset):
    """Samples (2 inputs `gap` frames apart, n_tgt targets between them) from loaded scenes
    (frames in RAM, or read from disk per sample when a scene has only file names)."""

    def __init__(self, scenes, n_tgt=6, min_gap=30, max_gap=60, holdout_every=8, split="train", length=10**9, seed=None):
        self.scenes, self.n_tgt, self.min_gap, self.max_gap = scenes, n_tgt, min_gap, max_gap
        self.he, self.split, self.length, self.seed = holdout_every, split, length, seed

    def held(self, i):
        return i % self.he == self.he // 2

    def __len__(self):
        return self.length

    def __getitem__(self, i):
        rng = random.Random(self.seed * 1000003 + i) if self.seed is not None else random
        si = i % len(self.scenes) if self.seed is not None else rng.randrange(len(self.scenes))  # training: random scene (each GPU / worker its own)
        sc = self.scenes[si]
        N = len(sc["c2w"])
        need = self.n_tgt if self.split == "train" else 1  # held-out frames are sparse: take what lies between the inputs
        for _ in range(10000):
            gap = rng.randint(self.min_gap, min(self.max_gap, N - 1))
            a = rng.randint(0, N - 1 - gap)
            b = a + gap
            if self.held(a) or self.held(b):
                continue
            pool = [k for k in range(a + 1, b) if self.held(k) == (self.split == "heldout")]
            if len(pool) >= need:
                break
        else:
            raise RuntimeError(f"no {self.split} sample with gap {self.min_gap}-{self.max_gap} in a {N}-frame scene")
        tgt = sorted(rng.sample(pool, min(self.n_tgt, len(pool))))
        idx = [a, b] + tgt
        c2w = normalise_poses(sc["c2w"][idx])
        return {"x": frames(sc, idx).float() / 255.0, "rays": plucker(c2w, sc["K"][idx]),
                "frames": torch.tensor(idx), "scene": si}
