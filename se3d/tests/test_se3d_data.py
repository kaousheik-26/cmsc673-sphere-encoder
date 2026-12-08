"""Unit tests for se3d/routes/r5_se3d/data.py (object folders, views, splits). CPU, synthetic objects.
Run: python -m pytest se3d/tests/test_se3d_data.py -q"""
import os.path as osp

import numpy as np
import torch
import torch.nn.functional as F

from se3d.routes.r5_se3d.data import (LOW_RING, OBJ_ROOT, Objects, caption_embeddings, heldout_objects, kmeans_split,
                                      load_views, merge_train_list, obj_dir)
from se3d.tests.se3d_fakes import make_object


def test_low_ring_is_12_views():
    assert LOW_RING == list(range(27, 39))


def test_obj_dir_resolves_relative_names():
    assert obj_dir("0_123") == osp.join(OBJ_ROOT, "0_123")
    assert obj_dir("/abs/obj") == "/abs/obj"


def test_load_views_composites_on_white(tmp_path):
    d = make_object(tmp_path, size=16, views=[27, 28])
    x = load_views(d, [27, 28])
    assert x.shape == (2, 3, 16, 16) and x.dtype == torch.float32
    assert torch.allclose(x[:, :, 0, 0], torch.ones(2, 3))  # transparent -> white
    assert torch.allclose(x[0, :, 8, 8], torch.tensor([1.0, 27 / 255, 0.0]))  # opaque red square, view id in green
    assert abs(x[1, 1, 8, 8].item() - 28 / 255) < 1e-6


def test_objects_dataset(tmp_path):
    dirs = [make_object(tmp_path, f"o{i}", views=[27, 30]) for i in range(3)]
    ds = Objects(dirs, [27, 30])
    assert len(ds) == 3 and ds[1].shape == (2, 3, 16, 16)
    x, i = Objects(dirs, [27, 30], ret_idx=True)[2]
    assert i == 2 and x.shape == (2, 3, 16, 16)


def test_merge_train_list_keeps_test_held_out():
    train, test = ["a", "b"], ["t"]
    assert merge_train_list(train, test, ["b", "", "t", "c", "d"]) == ["a", "b", "c", "d"]


def test_heldout_objects_is_fixed_and_sorted():
    test = [f"obj{i:03d}" for i in range(250)]
    a, b = heldout_objects(test, 40), heldout_objects(list(test), 40)
    assert a == b and a == sorted(a) and len(set(a)) == 40 and set(a) <= set(test)
    assert len(heldout_objects(test, 200)) == 200


def test_caption_embeddings_rows_by_name(tmp_path):
    p = str(tmp_path / "c.npz")
    np.savez(p, names=np.array(["x", "y", "z"]), emb=np.arange(6, dtype=np.float32).reshape(3, 2))
    e = caption_embeddings(p, ["z", "x"])
    assert e.dtype == torch.float32 and torch.equal(e, torch.tensor([[4.0, 5.0], [0.0, 1.0]]))
    assert torch.equal(caption_embeddings(np.load(p), ["y"]), torch.tensor([[2.0, 3.0]]))


def test_kmeans_split_takes_one_item_per_cluster():
    g = torch.Generator().manual_seed(0)
    A = torch.tensor([1.0, 0, 0]) + 0.01 * torch.randn(10, 3, generator=g)
    B = torch.tensor([0, 1.0, 0]) + 0.01 * torch.randn(10, 3, generator=g)
    X = F.normalize(torch.cat([A, B]), dim=1)
    idx = kmeans_split(X, 2)
    assert idx == sorted(idx) and len(set(idx)) == 2
    assert sum(i < 10 for i in idx) == 1  # one test object from each cluster
    assert kmeans_split(X, 2) == idx  # deterministic
