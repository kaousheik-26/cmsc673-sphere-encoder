"""
Unit tests for se3d/data/render_gso.py (protocol cameras and the per-object writer, with a
fake renderer). Real rendering needs a GPU (nvdiffrast) and the GSO meshes.

Run: python -m pytest se3d/tests/test_data_render_gso.py -q
"""
import json
import os
import sys

import numpy as np
import pytest
import torch

from se3d.data import render_gso as R
from se3d.geometry.cameras import cam_center


@pytest.mark.parametrize("name,n,radius", [("ring32", 32, 1.5), ("dev_orbit", 15, 1.5), ("sv3d21", 21, 2.0), ("ext8", 8, 1.5)])
def test_protocol_cams_counts_and_radius(name, n, radius):
    cams = R.protocol_cams(name)
    assert len(cams) == n
    for az, el, w2c in cams:
        assert np.linalg.norm(cam_center(np.asarray(w2c))) == pytest.approx(radius, rel=1e-5)


def test_protocol_cams_angles():
    assert [c[0] for c in R.protocol_cams("dev_orbit")][:3] == [0.0, 5.0, -5.0]
    assert R.protocol_cams("ring32")[3][:2] == (33.75, 30.0)
    assert [c[:2] for c in R.protocol_cams("ext8")][4] == (45.0, 60.0)
    with pytest.raises(ValueError):
        R.protocol_cams("nope")


class FakeRend:
    def render(self, mesh, K, w2c, H, W, **kw):
        g = torch.full((H, W), 0.5)
        return {"rgb": torch.stack([g] * 3, -1), "alpha": g, "depth": g * 3}


class FakeMesh:
    scale_info = {"axis": np.eye(3).tolist(), "normalize": "syncdreamer"}


def test_render_object_writes_views_and_cameras(tmp_path):
    cams = R.protocol_cams("ext8")[:2]
    K = np.eye(3)
    R.render_object(FakeRend(), FakeMesh(), cams, str(tmp_path / "o"), K, 8)
    meta = json.load(open(tmp_path / "o" / "cameras.json"))
    assert [f["file"] for f in meta["frames"]] == ["000.png", "001.png"]
    assert meta["frames"][1]["azimuth"] == 90.0 and meta["mesh"] == FakeMesh.scale_info
    assert np.allclose(np.load(tmp_path / "o" / "001_depth.npy"), 1.5)
    assert os.path.exists(tmp_path / "o" / "000.png")


def test_help_exits_cleanly(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["render_gso", "--help"])
    with pytest.raises(SystemExit) as e:
        R.main()
    assert e.value.code == 0
