"""
Unit tests for se3d/data/render_train_views.py (sharding and seeded camera sampling). Rendering needs a GPU.

Run: python -m pytest se3d/tests/test_data_render_train_views.py -q
"""
import sys

import numpy as np
import pytest

from se3d.data import render_train_views as T
from se3d.geometry.cameras import cam_center


def test_shard_objects_partitions_round_robin():
    objs = [f"o{i}" for i in range(7)]
    shards = [T.shard_objects(objs, s, 3) for s in range(3)]
    assert shards[0] == ["o0", "o3", "o6"]
    assert sorted(sum(shards, [])) == sorted(objs)


def test_object_cams_alternates_framings_and_is_seeded():
    sd, sv = T.object_cams("toy", 5, seed=0)
    assert len(sd) == 3 and len(sv) == 2
    assert all(np.linalg.norm(cam_center(w)) == pytest.approx(1.5, rel=1e-5) for _, _, w in sd)
    assert all(np.linalg.norm(cam_center(w)) == pytest.approx(2.0, rel=1e-5) for _, _, w in sv)
    sd2, _ = T.object_cams("toy", 5, seed=0)
    sd3, _ = T.object_cams("toy", 5, seed=1)
    assert [c[:2] for c in sd] == [c[:2] for c in sd2] != [c[:2] for c in sd3]


def test_help_exits_cleanly(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["render_train_views", "--help"])
    with pytest.raises(SystemExit) as e:
        T.main()
    assert e.value.code == 0
