"""
unit tests for sphere_ir/data.py: picking images one class at a time and
loading them center-cropped.

usage:
    python -m pytest tests/test_data.py
"""

import json

import numpy as np
import pytest
import torch
from PIL import Image

from sphere_ir.data import load_images, load_items, load_photo, pick_items


@pytest.fixture
def dataset(tmp_path):
    """a split of 5 images in 2 classes (3 + 2): a solid color per image,
    40 x 20 pixels with a white left half so the center crop is visible"""
    entries = []
    for i, (cls, color) in enumerate([(0, (255, 0, 0)), (0, (0, 255, 0)), (0, (0, 0, 255)),
                                      (1, (10, 20, 30)), (1, (200, 100, 50))]):
        arr = np.zeros((20, 40, 3), np.uint8)
        arr[:, :10] = 255
        arr[:, 10:] = color
        Image.fromarray(arr).save(tmp_path / f"img{i}.png")
        entries.append({"image_path": f"img{i}.png", "class_id": cls})
    with open(tmp_path / "val.json", "w") as f:
        for e in reversed(entries):  # out of order on purpose
            f.write(json.dumps(e) + "\n")
    return tmp_path


def test_pick_items_goes_one_class_at_a_time(dataset):
    picked = [it["image_path"] for it in pick_items(str(dataset), "val", 4)]
    assert picked == ["img0.png", "img3.png", "img1.png", "img4.png"]


def test_pick_items_stops_when_the_split_runs_out(dataset):
    assert len(pick_items(str(dataset), "val", 100)) == 5


def test_load_photo_center_crops_and_scales(dataset):
    x = load_photo(str(dataset / "img0.png"), 8)
    assert x.shape == (3, 8, 8) and x.dtype == torch.float32
    assert x.min() >= 0 and x.max() <= 1
    # the 20 x 20 center of a 40 x 20 image skips the white left quarter
    torch.testing.assert_close(x[:, 4, 4], torch.tensor([1.0, 0.0, 0.0]))


def test_load_items_returns_images_labels_and_names(dataset):
    picked = pick_items(str(dataset), "val", 3)
    x, labels, names = load_items(str(dataset), picked, 8)
    assert x.shape == (3, 3, 8, 8)
    assert labels.tolist() == [0, 1, 0]
    assert names == ["img0", "img3", "img1"]


def test_load_images_is_pick_then_load(dataset):
    a = load_images(str(dataset), "val", 2, 8)
    b = load_items(str(dataset), pick_items(str(dataset), "val", 2), 8)
    assert torch.equal(a[0], b[0]) and a[2] == b[2]
