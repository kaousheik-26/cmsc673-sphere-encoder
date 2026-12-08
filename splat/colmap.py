"""
reading a scene's colmap model (the binary sparse/0 files of mip-nerf 360).

    read_cameras(path)   cameras.bin  -> {camera id: (model, width, height, params)}
    read_images(path)    images.bin   -> {image id: (name, qvec, tvec, camera id)}
    read_points(path)    points3D.bin -> xyz, rgb, ids of the images that see each point
    load_scene(dir)      every photo's camera, sorted by name, scaled to the
                         resolution of the image folder used (images_4: 1/4)

the binary layout follows colmap's read_write_model.py.

usage:
    views = load_scene("workspace/datasets/mipnerf360/garden")
    views[0]["viewmat"], views[0]["K"], views[0]["hw"]
"""

import os.path as osp
import struct

import numpy as np
from PIL import Image

# colmap camera model id -> number of intrinsic parameters
NUM_PARAMS = {0: 3, 1: 4, 2: 4, 3: 5, 4: 8, 5: 8}


def read_cameras(path):
    """cameras.bin as {camera id: (model id, width, height, params)}"""
    cams = {}
    with open(path, "rb") as f:
        for _ in range(struct.unpack("<Q", f.read(8))[0]):
            cid, model, w, h = struct.unpack("<iiQQ", f.read(24))
            n = NUM_PARAMS[model]
            cams[cid] = (model, w, h, struct.unpack("<" + "d" * n, f.read(8 * n)))
    return cams


def read_images(path):
    """images.bin as {image id: (file name, qvec wxyz, tvec, camera id)}. the
    2d keypoints that follow each image are skipped"""
    images = {}
    with open(path, "rb") as f:
        for _ in range(struct.unpack("<Q", f.read(8))[0]):
            iid, qw, qx, qy, qz, tx, ty, tz, cid = struct.unpack("<idddddddi", f.read(64))
            name = b""
            while (c := f.read(1)) != b"\x00":
                name += c
            n2d = struct.unpack("<Q", f.read(8))[0]
            f.seek(24 * n2d, 1)
            images[iid] = (name.decode(), np.array([qw, qx, qy, qz]), np.array([tx, ty, tz]), cid)
    return images


def read_points(path):
    """points3D.bin as xyz [N, 3] float32, rgb [N, 3] in [0, 1], and for each
    point the set of image ids that see it"""
    xyz, rgb, seen = [], [], []
    with open(path, "rb") as f:
        for _ in range(struct.unpack("<Q", f.read(8))[0]):
            v = struct.unpack("<QdddBBBd", f.read(43))  # id, xyz, rgb, error
            xyz.append(v[1:4])
            rgb.append(v[4:7])
            n = struct.unpack("<Q", f.read(8))[0]
            # the track is (image id, point2d index) pairs of int32
            seen.append(set(np.frombuffer(f.read(8 * n), dtype=np.int32)[0::2].tolist()))
    return np.array(xyz, np.float32), np.array(rgb, np.float32) / 255.0, seen


def qvec_to_rot(q):
    """rotation matrix [3, 3] of a unit quaternion (w, x, y, z)"""
    w, x, y, z = q
    return np.array([
        [1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * w * z, 2 * x * z + 2 * w * y],
        [2 * x * y + 2 * w * z, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * w * x],
        [2 * x * z - 2 * w * y, 2 * y * z + 2 * w * x, 1 - 2 * x * x - 2 * y * y],
    ])


def intrinsics(model, params, scale):
    """the 3x3 camera matrix of a colmap camera, scaled to another resolution.
    distortion parameters (radial, opencv) are ignored"""
    if model in (0, 2, 3):  # SIMPLE_PINHOLE, SIMPLE_RADIAL, RADIAL: f cx cy ...
        fx = fy = params[0]
        cx, cy = params[1], params[2]
    elif model in (1, 4):  # PINHOLE, OPENCV: fx fy cx cy ...
        fx, fy, cx, cy = params[:4]
    else:
        raise ValueError(f"camera model {model} not supported")
    return np.array([[fx * scale, 0, cx * scale], [0, fy * scale, cy * scale], [0, 0, 1]])


def load_scene(scene_dir, image_dir="images_4"):
    """every photo of a scene, sorted by file name, as dicts with id, name,
    path, viewmat (world to camera, [4, 4]), K ([3, 3] at the image folder's
    resolution) and hw (image height, width). all photos share one size"""
    cams = read_cameras(osp.join(scene_dir, "sparse/0/cameras.bin"))
    images = read_images(osp.join(scene_dir, "sparse/0/images.bin"))
    views = []
    for iid, (name, q, t, cid) in sorted(images.items(), key=lambda kv: kv[1][0]):
        model, w, h, p = cams[cid]
        path = osp.join(scene_dir, image_dir, name)
        if not views:
            with Image.open(path) as im:
                W, H = im.size
        else:
            H, W = views[0]["hw"]
        viewmat = np.eye(4)
        viewmat[:3, :3] = qvec_to_rot(q)
        viewmat[:3, 3] = t
        views.append(dict(id=iid, name=name, path=path, viewmat=viewmat, K=intrinsics(model, p, W / w),
                          hw=(H, W)))
    return views
