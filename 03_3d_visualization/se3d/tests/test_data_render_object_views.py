"""
Unit tests for se3d/data/render_object_views.py (seeded camera sampling). Rendering needs a GPU.

Run: python -m pytest se3d/tests/test_data_render_object_views.py -q
"""
import sys

import pytest

from se3d.data import render_object_views as V


def test_sample_cams_ranges_and_prefix_stability():
    c8, c3 = V.sample_cams("toy", 8), V.sample_cams("toy", 3)
    assert c8[:3] == c3  # the first N cameras do not change when more are asked for
    assert all(0 <= a < 360 and -10 <= e <= 60 for a, e in c8)
    assert V.sample_cams("other", 3) != c3


def test_help_exits_cleanly(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["render_object_views", "--help"])
    with pytest.raises(SystemExit) as e:
        V.main()
    assert e.value.code == 0
