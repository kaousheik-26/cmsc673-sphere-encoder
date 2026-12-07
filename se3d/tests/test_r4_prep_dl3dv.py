"""
Unit tests for se3d/data/prep_dl3dv.py (scene order, scene conversion, CLI defaults).
Uses a tiny synthetic DL3DV scene in pytest's tmp_path; no download and no network.

Run: python -m pytest se3d/tests/test_r4_prep_dl3dv.py -q
"""
import json

import torch

from se3d.data import prep_dl3dv as P
from se3d.routes.r4_lvsm.data import load_prepped, load_scene
from se3d.tests.test_r4_data import make_dl3dv_scene


def test_order_scenes_local_first_then_buckets_numerically():
    remote = ["10K/a.zip", "2K/b.zip", "1K/z.zip", "1K/c.zip", "README.md"]
    assert P.order_scenes(["1K/z"], remote) == ["1K/z", "1K/c", "2K/b", "10K/a"]


def test_order_scenes_ignores_non_zip_files():
    assert P.order_scenes([], ["1K/a.zip", "1K/a.json", ".gitattributes"]) == ["1K/a"]


def test_scene_order_reads_existing_file(tmp_path):
    (tmp_path / "scenes.txt").write_text("1K/b\n1K/a\n")
    assert P.scene_order(str(tmp_path)) == ["1K/b", "1K/a"]  # existing file wins: no listing, no network


def test_write_scene_files_and_cameras(tmp_path):
    make_dl3dv_scene(tmp_path / "raw", n=5)
    P.write_scene(str(tmp_path / "raw"), str(tmp_path / "out"), stride=2)
    files = sorted(p.name for p in (tmp_path / "out").iterdir())
    assert files == ["00000.jpg", "00001.jpg", "00002.jpg", "cams.json"]
    cams = json.loads((tmp_path / "out" / "cams.json").read_text())
    ref = load_scene(str(tmp_path / "raw"))
    assert cams["stride"] == 2 and len(cams["c2w"]) == 3
    assert torch.allclose(torch.tensor(cams["c2w"], dtype=torch.float64), ref["c2w"][::2])
    assert torch.allclose(torch.tensor(cams["K"]), ref["K"][0])


def test_written_scene_loads_back(tmp_path):
    make_dl3dv_scene(tmp_path / "raw", n=4)
    P.write_scene(str(tmp_path / "raw"), str(tmp_path / "out"))
    sc = load_prepped(str(tmp_path / "out"))
    ref = load_scene(str(tmp_path / "raw"))
    assert sc["images"].shape == ref["images"].shape == (4, 3, 256, 256)
    assert (sc["images"].float() - ref["images"].float()).abs().mean() < 2  # JPEG q95 of flat frames


def test_parser_defaults_are_unchanged():
    a = P.build_parser().parse_args([])
    assert (a.n, a.shard, a.nshards, a.stride, a.out) == (1000, 0, 1, 1, P.OUT)
