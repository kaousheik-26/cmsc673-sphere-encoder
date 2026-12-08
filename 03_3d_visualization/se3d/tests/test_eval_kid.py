"""
Unit tests for se3d/eval/kid.py (unbiased KID estimator).
The Inception feature test runs only when torch-fidelity's Inception weights are already cached.

Run: python -m pytest se3d/tests/test_eval_kid.py -q
"""
import glob
import os.path as osp

import pytest
import torch

from se3d.eval import kid as K


def _kid_loops(x, y):
    d = x.shape[1]
    k = lambda a, b: (float(a @ b) / d + 1) ** 3
    n, m = len(x), len(y)
    sxx = sum(k(x[i], x[j]) for i in range(n) for j in range(n) if i != j) / (n * (n - 1))
    syy = sum(k(y[i], y[j]) for i in range(m) for j in range(m) if i != j) / (m * (m - 1))
    sxy = sum(k(x[i], y[j]) for i in range(n) for j in range(m)) / (n * m)
    return sxx + syy - 2 * sxy


def test_kid_matches_explicit_sums():
    x = torch.randn(4, 3, dtype=torch.float64)
    y = torch.randn(5, 3, dtype=torch.float64)
    assert K.kid(x, y) == pytest.approx(_kid_loops(x, y), rel=1e-10)


def test_kid_grows_with_distribution_shift():
    x = torch.randn(64, 8, dtype=torch.float64)
    y = torch.randn(64, 8, dtype=torch.float64)
    assert abs(K.kid(x, y)) < K.kid(x, y + 2.0)


_INC = glob.glob(osp.join(torch.hub.get_dir(), "checkpoints", "*inception*"))


@pytest.mark.skipif(not _INC, reason="Inception weights not in the torch hub cache")
def test_inception_features_shape():
    pytest.importorskip("torch_fidelity")
    f = K.inception_features(torch.rand(3, 3, 64, 64), batch=2)
    assert f.shape == (3, 2048) and f.dtype == torch.float64
