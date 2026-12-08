"""
picking and loading images.

flowers-102 is listed in <data_dir>/<split>.json, one json object per line
with "image_path" (relative to data_dir) and "class_id". images are center
cropped the way the sphere encoder was trained (ADM crop) and returned as
[N, 3, size, size] float tensors in [0, 1].

usage:
    clean, labels, names = load_images("workspace/datasets/flowers-102", "val", 32, 512)
"""

import json
import os.path as osp
from collections import defaultdict

import numpy as np
import torch
from PIL import Image

from sphere.loader import center_crop_arr


def pick_items(data_dir, split, num_images):
    """num_images entries of the split, one per class in turn: the first image
    (by path) of every class, then the second of every class, and so on. the
    same arguments always pick the same images"""
    with open(osp.join(data_dir, f"{split}.json")) as f:
        items = [json.loads(line) for line in f if line.strip()]
    by_class = defaultdict(list)
    for it in sorted(items, key=lambda it: it["image_path"]):
        by_class[it["class_id"]].append(it)
    picked, rnd = [], 0
    while len(picked) < num_images and any(len(v) > rnd for v in by_class.values()):
        for c in sorted(by_class):
            if rnd < len(by_class[c]) and len(picked) < num_images:
                picked.append(by_class[c][rnd])
        rnd += 1
    return picked


def load_photo(path, image_size):
    """one image file, center-cropped to image_size: [3, size, size] in [0, 1]"""
    arr = np.asarray(center_crop_arr(Image.open(path).convert("RGB"), image_size), dtype=np.float32)
    return torch.from_numpy(arr).permute(2, 0, 1) / 255.0


def load_items(data_dir, picked, image_size):
    """the images of picked split entries: images [N, 3, size, size], class
    labels [N] and file names without extension"""
    xs = [load_photo(osp.join(data_dir, it["image_path"]), image_size) for it in picked]
    names = [osp.splitext(osp.basename(it["image_path"]))[0] for it in picked]
    labels = torch.tensor([it["class_id"] for it in picked], dtype=torch.long)
    return torch.stack(xs), labels, names


def load_images(data_dir, split, num_images, image_size):
    """load_items of pick_items: the first num_images of the split, one per
    class in turn"""
    return load_items(data_dir, pick_items(data_dir, split, num_images), image_size)
