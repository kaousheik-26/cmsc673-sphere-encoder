"""
Unit tests for the helpers of se3d/routes/r4_lvsm/render.py (CLI defaults, frame window, metric split).
Rendering itself needs a GPU and the model weights and is not tested here.

Run: python -m pytest se3d/tests/test_r4_render.py -q
"""
import pytest
import torch

from se3d.routes.r4_lvsm import render as R


def test_parser_defaults_are_unchanged():
    a = R.build_parser().parse_args(["--model_dir", "m", "--out", "o"])
    assert (a.gap, a.start, a.scene, a.weights) == (60, None, None, None)


def test_window_is_centred_by_default():
    a, b, _ = R.window(n_frames=100, gap=30)
    assert (a, b) == (35, 65)


def test_window_lists_inputs_then_every_frame_between():
    a, b, idx = R.window(n_frames=100, gap=5, start=10)
    assert (a, b) == (10, 15) and idx == [10, 15, 11, 12, 13, 14]


def test_split_metrics_separates_heldout_frames():
    ps = torch.tensor([10.0, 20.0, 30.0, 40.0])
    lp = torch.tensor([0.1, 0.2, 0.3, 0.4])
    held = torch.tensor([False, True, False, True])
    m = R.split_metrics(ps, lp, held)
    assert m["train_frames"] == pytest.approx({"psnr": 20.0, "lpips": 0.2})
    assert m["heldout_frames"] == pytest.approx({"psnr": 30.0, "lpips": 0.3})
