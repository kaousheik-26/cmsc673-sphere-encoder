"""
Unit tests for se3d/probes/p4_token_warp.py (target-token -> source-token mapping with GT depth).
token_source_index runs on CUDA only, so its tests are marked gpu; the full probe also needs
the SE2 weights and is not run here.

Run: python -m pytest se3d/tests/test_probes_p4_token_warp.py -q
"""
import sys

import pytest
import torch

from se3d.geometry.cameras import orbit_w2c, syncdreamer_K
from se3d.probes import p4_token_warp as P


def _views(dev="cuda"):
    alpha = torch.zeros(2, 256, 256, device=dev)
    alpha[:, 64:192, 64:192] = 1
    depth = alpha * 1.5
    w2c = torch.stack([torch.tensor(orbit_w2c(0.0, 30.0, 1.5), dtype=torch.float32)] * 2).to(dev)
    return {"alpha": alpha, "depth": depth, "w2c": w2c, "K": torch.tensor(syncdreamer_K(256), dtype=torch.float32, device=dev)}


@pytest.mark.gpu
def test_same_camera_maps_every_object_token_to_itself():
    idx = P.token_source_index(_views(), 1).cpu()
    on = torch.zeros(16, 16, dtype=torch.bool)
    on[4:12, 4:12] = True
    on = on.flatten()
    assert (idx[on] == torch.arange(256)[on]).all() and (idx[~on] == -1).all()


@pytest.mark.gpu
def test_missing_source_depth_marks_tokens_disoccluded():
    v = _views()
    v["depth"][0, 64:128] = 0  # source has no depth on the top half of the object
    idx = P.token_source_index(v, 1).cpu().view(16, 16)
    assert (idx[4:8, 4:12] == -2).all() and (idx[8:12, 4:12] >= 0).all()


def test_help_exits_cleanly(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["p4_token_warp", "--help"])
    with pytest.raises(SystemExit) as e:
        P.main()
    assert e.value.code == 0
