"""
Unit tests for se3d/routes/r2_pattern.py: unit / angle helpers, the pattern statistics of
latent deltas, ridge lambda selection by cross-validation and the command line.

Run: python -m pytest se3d/tests/test_r2_pattern.py -q
"""
import pytest
import torch

from se3d.routes import r2_pattern as PA


def test_unit_and_ang():
    x = torch.tensor([[3.0, 4.0], [0.0, 0.0]])
    assert torch.allclose(PA.unit(x), torch.tensor([[0.6, 0.8], [0.0, 0.0]]))
    assert PA.ang(torch.tensor([1.0, 0.0]), torch.tensor([0.0, 2.0])).item() == pytest.approx(90.0)


def test_pattern_stats_shared_delta_is_fully_coherent():
    O, T, C, deltas = 5, 4, 3, [-34, -17, 17, 34]
    base = torch.randn(T * C)
    dl = torch.stack([torch.stack([base * (1 + d / 34) for d in deltas]) for _ in range(O)])  # [O,4,T*C]
    dl[:, 0] = -dl[:, 3]
    M = torch.zeros(O, T, dtype=torch.bool)
    M[:, :2] = True
    s = PA.pattern_stats(dl, deltas, M, T, C)
    assert s["by_delta"][17]["coherence"] == pytest.approx(1.0) and s["by_delta"][17]["pair_cos"] == pytest.approx(1.0)
    assert s["by_delta"][34]["cos_plus_minus"] == pytest.approx(-1.0)
    assert s["composition"]["17->34"]["size_ratio"] == pytest.approx(4 / 3)
    assert s["by_delta"][17]["obj_token_share"] == 0.5 and s["random_coherence"] == pytest.approx(5 ** -0.5)


def test_ridge_cv_lambda_prefers_small_lambda_on_clean_data():
    X1 = torch.cat([torch.randn(40, 3), torch.ones(40, 1)], 1)
    Y = X1 @ torch.randn(4, 5)
    lam, err = PA.ridge_cv_lambda(X1, Y)
    assert lam == 1e-1 and err < 1.0


def test_parser_defaults():
    a = PA.build_parser().parse_args(["--out", "o"])
    assert a.n_test == 40 and a.pca_k == 64
