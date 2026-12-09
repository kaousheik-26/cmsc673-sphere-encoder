"""
Shared pytest configuration for the se3d unit tests.

Usage (from <repo>/03_3d_visualization):
    python -m pytest se3d/tests -q                 # all unit tests (CPU; GPU-only tests are skipped)
    python -m pytest se3d/tests -q -m gpu          # only the tests that need a CUDA GPU

- Puts 03_3d_visualization/ (for `import se3d`) and the repository root (for `import sphere`) on sys.path,
  so the tests work without installing anything.
- Registers the `gpu` marker: tests marked @pytest.mark.gpu are skipped automatically when CUDA is not available.
- Fixes the random seeds so every test is deterministic.
"""
import os
import random
import sys

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))  # 03_3d_visualization/
REPO = os.path.dirname(ROOT)                                                  # repository root (sphere/)
for _p in (REPO, ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def pytest_configure(config):
    config.addinivalue_line("markers", "gpu: test needs a CUDA GPU (skipped when none is available)")


def pytest_collection_modifyitems(config, items):
    import torch
    if torch.cuda.is_available():
        return
    skip = pytest.mark.skip(reason="needs a CUDA GPU")
    for item in items:
        if "gpu" in item.keywords:
            item.add_marker(skip)


@pytest.fixture(autouse=True)
def _seed():
    import numpy as np
    import torch
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    yield
