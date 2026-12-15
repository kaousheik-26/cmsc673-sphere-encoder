"""
Unit tests for se3d/data/prep_objaverse.py (camera conversion, license order, --views
parsing, retrying fetch and the per-object download), with fake HTTP; no network.

Run: python -m pytest se3d/tests/test_data_prep_objaverse.py -q
"""
import io
import json
import os
import sys

import numpy as np
import pytest
from PIL import Image

from se3d.data import prep_objaverse as P


def _cam_json(origin=(0.0, -2.0, 0.0)):
    # camera at origin looking along +y (OpenCV axes: x right, y down, z forward)
    return {"origin": list(origin), "x": [1, 0, 0], "y": [0, 0, -1], "z": [0, 1, 0],
            "x_fov": np.deg2rad(60), "y_fov": np.deg2rad(60), "scale": 1.0, "offset": [0, 0, 0], "bbox": None}


def test_camera_projects_the_world_origin_to_the_image_centre():
    w2c, K = P.camera(_cam_json(), size=64)
    x = K @ (w2c[:3, :3] @ np.zeros(3) + w2c[:3, 3])
    assert np.allclose(x[:2] / x[2], [32, 32]) and x[2] == pytest.approx(2.0)
    assert K[0, 0] == pytest.approx(32 / np.tan(np.deg2rad(30)))


def test_ccby_order_keeps_by_and_cc0_in_a_fixed_shuffle():
    idx2uid = {f"0/{i}": f"000-001/u{i}.glb" for i in range(20)}
    lic = {f"u{i}": ["by", "cc0", "by-nc"][i % 3] for i in range(19)}  # u19 has no license entry
    order, counts = P.ccby_order(idx2uid, lic)
    assert counts == {"by": 7, "cc0": 6, "by-nc": 6, None: 1}
    assert sorted(order) == sorted(f"0/{i}" for i in range(19) if i % 3 != 2)
    assert order == P.ccby_order(idx2uid, lic)[0]


def test_parse_views():
    assert P.parse_views(None) == (range(40), 20)
    assert P.parse_views("27-38") == (range(27, 39), 12)


class _Resp:
    def __init__(self, code, content=b""):
        self.status_code, self.content = code, content

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(self.status_code)


class _Session:
    def __init__(self, codes):
        self.codes, self.calls = list(codes), 0

    def get(self, url, headers=None, timeout=None):
        self.calls += 1
        return _Resp(self.codes.pop(0), b"body")


def test_fetch_retries_then_returns(monkeypatch):
    s = _Session([500, 503, 200])
    monkeypatch.setattr(P._TL, "s", s, raising=False)
    monkeypatch.setattr(P.time, "sleep", lambda t: None)
    assert P.fetch("u") == b"body" and s.calls == 3


def test_fetch_raises_missing_on_404_without_retry(monkeypatch):
    s = _Session([404, 200])
    monkeypatch.setattr(P._TL, "s", s, raising=False)
    with pytest.raises(P.Missing):
        P.fetch("u")
    assert s.calls == 1


def _fake_fetch(missing_views):
    buf = io.BytesIO()
    Image.fromarray(np.full((32, 32, 4), 200, np.uint8)).save(buf, format="PNG")

    def fetch(url, tries=4, headers=None):
        v = int(url.rsplit("/", 1)[1].split(".")[0])
        if v in missing_views:
            raise P.Missing(url)
        return buf.getvalue() if url.endswith(".png") else json.dumps(_cam_json()).encode()
    return fetch


def test_download_object_writes_views_and_cameras(tmp_path, monkeypatch):
    monkeypatch.setattr(P, "fetch", _fake_fetch({1}))
    assert P.download_object("7/123", str(tmp_path), size=16, views=range(3), need=2) == "ok"
    od = tmp_path / "7_123"
    meta = json.load(open(od / "cameras.json"))
    assert [f["file"] for f in meta["frames"]] == ["00.png", "02.png"]
    assert Image.open(od / "00.png").size == (16, 16) and not (od / "cameras.json.tmp").exists()
    assert P.download_object("7/123", str(tmp_path), views=range(3)) == "skip"


def test_download_object_reports_missing_without_cameras(tmp_path, monkeypatch):
    monkeypatch.setattr(P, "fetch", _fake_fetch({1}))
    assert P.download_object("7/9", str(tmp_path), size=16, views=range(3), need=3) == "missing"
    assert not os.path.exists(tmp_path / "7_9" / "cameras.json")
    assert P.download_object("7/8", str(tmp_path), min_free_gb=1e12) == "nospace"


def test_help_exits_cleanly(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["prep_objaverse", "--help"])
    with pytest.raises(SystemExit) as e:
        P.main()
    assert e.value.code == 0
