"""
Unit tests for the helpers of se3d/routes/r4_lvsm/eval_unseen.py (CLI defaults, sample order, result summary).
The evaluation itself needs a GPU, the SE2 / LVSM weights and the prepared DL3DV scenes and is not tested here.

Run: python -m pytest se3d/tests/test_r4_eval_unseen.py -q
"""
import pytest

from se3d.routes.r4_lvsm import eval_unseen as E


def test_parser_defaults_are_unchanged():
    a = E.build_parser().parse_args(["--models", "m", "--out", "o"])
    assert (a.first, a.n, a.samples, a.gap, a.frame_stride, a.scene_list) == (1000, 50, 2, 60, 1, None)


def test_sample_order_groups_samples_by_scene():
    idx = E.sample_order(n_scenes=3, samples=2)
    assert idx == [0, 3, 1, 4, 2, 5]
    assert [j % 3 for j in idx] == [0, 0, 1, 1, 2, 2]  # SceneViews(seed=...) maps index j to scene j % n


def test_sample_order_indices_are_distinct():
    idx = E.sample_order(n_scenes=5, samples=4)
    assert len(idx) == 20 and len(set(idx)) == 20


def test_summarise_means_over_all_views():
    per = {"ours": {"s1": {"psnr": [10.0, 20.0], "lpips": [0.1, 0.3]}, "s2": {"psnr": [30.0], "lpips": [0.5]}}}
    r = E.summarise(per)["ours"]
    assert r["psnr"] == pytest.approx(20.0) and r["lpips"] == pytest.approx(0.3)


def test_summarise_per_scene_means():
    per = {"ours": {"s1": {"psnr": [10.0, 20.0], "lpips": [0.1, 0.3]}, "s2": {"psnr": [30.0], "lpips": [0.5]}}}
    ps = E.summarise(per)["ours"]["per_scene"]
    assert ps["s1"] == pytest.approx({"psnr": 15.0, "lpips": 0.2}) and ps["s2"] == pytest.approx({"psnr": 30.0, "lpips": 0.5})


def test_summarise_keeps_row_order():
    per = {k: {"s": {"psnr": [1.0], "lpips": [0.0]}} for k in ("LVSM", "SE2", "ours")}
    assert list(E.summarise(per)) == ["LVSM", "SE2", "ours"]
