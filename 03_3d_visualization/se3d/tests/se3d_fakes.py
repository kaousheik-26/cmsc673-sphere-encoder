"""
Small fakes shared by the SE3D unit tests (se3d/tests/test_se3d_*.py): a tiny Sphere3D that runs on CPU in
milliseconds, and a synthetic G-Objaverse object folder (RGBA ring views + cameras.json) written to a temp dir.
"""
import json
import os.path as osp

import numpy as np
from PIL import Image

from se3d.geometry.cameras import orbit_w2c
from se3d.routes.r5_se3d.model import Sphere3D

TINY = dict(K=4, N=8, C_in=16, d=32, depth=2, heads=2, C_lat=6, attn="alt")


def tiny_se3d(**kw):
    """Sphere3D with 4 views x 8 tokens x 16 channels (eval mode, CPU)."""
    return Sphere3D(**{**TINY, **kw}).eval()


def make_object(root, name="obj_0", size=16, views=range(40), elev=10.0, radius=2.0):
    """Write an object folder: views as RGBA PNGs (a red square on a transparent background, view id in the green
    channel) and a cameras.json with orbit cameras (view 27 + k = azimuth 30 k). Returns the folder path."""
    d = osp.join(str(root), name)
    import os
    os.makedirs(d, exist_ok=True)
    for v in views:
        a = np.zeros((size, size, 4), np.uint8)
        a[size // 4: 3 * size // 4, size // 4: 3 * size // 4] = [255, v, 0, 255]
        Image.fromarray(a, "RGBA").save(osp.join(d, f"{v:02d}.png"))
    frames = [{"view": 27 + k, "w2c": orbit_w2c(30.0 * k, elev, radius).tolist()} for k in range(12)]
    json.dump({"frames": frames}, open(osp.join(d, "cameras.json"), "w"))
    return d
