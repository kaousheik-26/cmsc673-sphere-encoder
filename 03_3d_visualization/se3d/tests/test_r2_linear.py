"""
Unit tests for se3d/routes/r2_linear.py: kernel ridge regression, the seeded held-out split,
tangent-delta statistics and the command line. The analysis itself needs a GPU and SE2.

Run: python -m pytest se3d/tests/test_r2_linear.py -q
"""
import pytest
import torch

from se3d.routes import r2_linear as LI


def test_kernel_ridge_recovers_a_linear_map():
    X = torch.randn(40, 5, dtype=torch.float64)
    Wt = torch.randn(5, 3, dtype=torch.float64)
    Xte = torch.randn(7, 5, dtype=torch.float64)
    pred = LI.kernel_ridge(X, X @ Wt, Xte, 1e-9)
    assert torch.allclose(pred, Xte @ Wt, atol=1e-5)


def test_split_test_size_and_seed():
    objs = [f"o{i}" for i in range(40)]
    te = LI.split_test(objs, 0.2)
    assert len(te) == 8 and te <= set(objs) and te == LI.split_test(objs, 0.2)
    assert len(LI.split_test(objs[:10], 0.2)) == 5  # at least 5


def test_tangent_stats_rank_one_deltas():
    v = torch.randn(1, 4, 3)
    V = torch.arange(1, 7, dtype=torch.float32).view(6, 1, 1) * v  # all deltas on one line
    s = LI.tangent_stats(V, radius=2.0)
    assert list(s) == ["pca_top1", "pca_top5", "pca_top10", "frac_token_mean", "mean_delta_angle_deg"]
    assert s["pca_top1"] == pytest.approx(1.0)
    const = torch.ones(3, 4, 3)
    assert LI.tangent_stats(const, 1.0)["frac_token_mean"] == pytest.approx(1.0)


def test_parser_defaults():
    a = LI.build_parser().parse_args(["--run1", "a", "--run2", "b", "--out", "o"])
    assert a.lams == [1e-3, 1e-2, 1e-1, 1.0] and a.test_frac == 0.2
