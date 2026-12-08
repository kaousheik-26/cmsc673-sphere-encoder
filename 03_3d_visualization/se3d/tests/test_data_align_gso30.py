"""
Unit tests for se3d/data/align_gso30.py (rotation candidates and the coarse-to-fine search).
Rendering the meshes needs a GPU and the GSO30 data and is not tested here.

Run: python -m pytest se3d/tests/test_data_align_gso30.py -q
"""
import sys

import numpy as np
import pytest

from se3d.data import align_gso30 as A


def test_rot24_gives_24_distinct_proper_rotations():
    rs = A.rot24()
    assert len(rs) == 24
    for R in rs:
        assert np.allclose(R @ R.T, np.eye(3)) and np.isclose(np.linalg.det(R), 1)
    assert len({R.tobytes() for R in rs}) == 24


def test_yaw_rotates_x_towards_y():
    assert np.allclose(A.yaw(90) @ [1, 0, 0], [0, 1, 0])
    assert np.allclose(A.yaw(30) @ A.yaw(-30), np.eye(3))


def test_search_rotation_recovers_a_known_rotation_with_half_degree_yaw():
    target = A.yaw(37.5) @ A.rot24()[7]
    R0, y0 = A.search_rotation(lambda R: (-float(np.abs(R - target).sum()), []))
    assert np.allclose(A.yaw(y0) @ R0, target)
    assert y0 % 5 != 0 and (2 * y0) % 1 == 0  # found by the 0.5 deg refinement, not the 5 deg grid


def test_help_exits_cleanly(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["align_gso30", "--help"])
    with pytest.raises(SystemExit) as e:
        A.main()
    assert e.value.code == 0
