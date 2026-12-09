"""Real-frame loader for the Animal Kingdom JPEG cache (pixel loss targets aligned with the SE2 latent cache).

Cache (built by scripts/ak_extract_frames.py): <FRAMES>/<VIDEO_ID>/<j:05d>.jpg, j = 0..n_frames-1 = the 8 fps
frames of that video's latent block, i.e. latent row `start + j` of rank{r}/latents.f16 (start/n_frames from
rank{r}/index.json). Same preprocessing as the latents (spherevideo.ucf101.read_clip: 8 fps, short side -> 256
bicubic, centre crop 256), saved as JPEG q95 4:4:4. Decode with PIL (the writer) for bit-exact reproducibility.

A manifest.csv window (shard, offset) starts at video frame  first_frame = offset - start  (start of its video).

  from scripts.ak_frames import load_window
  x = load_window("AABGBPZC", first_frame=4, idx_list=range(33))   # uint8 [33, 3, 256, 256]
"""
import os.path as osp

import numpy as np
import torch
from PIL import Image

FRAMES = "/fs/gamma-projects/audio/aryanvib/datasets/animal_kingdom/frames256_fps8"


def frame_path(video_id: str, j: int, root: str = FRAMES) -> str:
    return osp.join(root, video_id, f"{j:05d}.jpg")


def load_frame(video_id: str, j: int, root: str = FRAMES) -> np.ndarray:
    """uint8 [256, 256, 3] RGB."""
    with Image.open(frame_path(video_id, j, root)) as im:
        return np.asarray(im.convert("RGB"))


def load_window(video_id: str, first_frame: int, idx_list, root: str = FRAMES) -> torch.Tensor:
    """Frames first_frame + i for i in idx_list of one video block -> uint8 tensor [K, 3, 256, 256]
    (same layout as read_clip; to [-1, 1] with spherevideo.ucf101.to_unit)."""
    a = np.stack([load_frame(video_id, first_frame + int(i), root) for i in idx_list])
    return torch.from_numpy(a).permute(0, 3, 1, 2).contiguous()
