"""
Unit tests for se3d/routes/r2_scale_analysis.py: structure statistics of latent moves at the
six camera steps and the command line. The full analysis needs a GPU, SE2 and the search parts.

Run: python -m pytest se3d/tests/test_r2_scale_analysis.py -q
"""
import pytest
import torch

from se3d.routes import r2_scale_analysis as SA


def test_move_structure_opposite_and_scaled_moves():
    D = [15, 45, 90, -15, -45, -90]
    T, C, n = 4, 2, 6
    base = torch.randn(n, T * C)
    dl = torch.stack([base * (d / 15) for d in D], 1)  # -d is the opposite of +d, sizes scale with |d|
    r = SA.move_structure(dl, D, T, C)
    assert r["cos(15,-15)"] == pytest.approx(-1.0) and r["cos(15,45)"] == pytest.approx(1.0)
    assert r["size(45)/size(15)"] == pytest.approx(3.0) and r["size(90)/size(45)"] == pytest.approx(2.0)
    assert set(r["pca_explained"]) == {1, 10} and r["random_coherence"] == pytest.approx(n ** -0.5)


def test_parser_defaults():
    a = SA.build_parser().parse_args(["--out", "o"])
    assert (a.n_test, a.n_eval, a.n_stat, a.pca_k) == (1000, 200, 2000, 256)
