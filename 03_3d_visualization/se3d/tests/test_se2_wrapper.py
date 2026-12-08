"""
Unit tests for se3d/se2/wrapper.py (checkpoint lookup, label/angle handling, sphere rotations).
The test that builds the real SE2 model needs a GPU and the checkpoint on disk, else it is skipped.

Run: python -m pytest se3d/tests/test_se2_wrapper.py -q
"""
import json
import math
import os
import os.path as osp

import pytest
import torch

from se3d.se2 import wrapper as W


def _angle(a, b):
    c = (a * b).sum() / (a.norm() * b.norm())
    return math.degrees(math.acos(float(c.clamp(-1, 1))))


def test_rotate_away_from_same_point_returns_input():
    z = torch.randn(1, 4, 8) * 10
    assert torch.allclose(W.rotate_away_from(z, z, 30.0), z)


def test_rotate_away_from_keeps_norm_and_adds_angle():
    z = torch.tensor([[1.0, 0.0, 0.0]]) * 5
    ref = torch.tensor([[math.cos(math.radians(60)), math.sin(math.radians(60)), 0.0]])
    out = W.rotate_away_from(z, ref, 10.0)
    assert out.norm().item() == pytest.approx(5.0, rel=1e-5)
    assert _angle(out[0], ref[0]) == pytest.approx(70.0, abs=1e-3)
    assert torch.equal(W.SE2.rotate_away_from(z, ref, 10.0), out)


def test_normalize_name_strips_wrappers():
    assert W._normalize_name("module.encoder.blk.w") == "encoder.blk.w"
    assert W._normalize_name("encoder._orig_mod.blk.w") == "encoder.blk.w"
    assert W._normalize_name("encoder.blk.w") == "encoder.blk.w"


def test_resolve_exp_dir(tmp_path):
    assert W.resolve_exp_dir(str(tmp_path)) == str(tmp_path)
    (tmp_path / "experiments" / W.MODELS["base-256"]).mkdir(parents=True)
    got = W.resolve_exp_dir("base-256", workspace=str(tmp_path))
    assert got == osp.join(str(tmp_path), "experiments", W.MODELS["base-256"])
    with pytest.raises(AssertionError):
        W.resolve_exp_dir("missing", workspace=str(tmp_path))


def test_latest_ckpt_picks_last_sorted(tmp_path):
    (tmp_path / "ckpt").mkdir()
    for n in ["ep_0001.pth", "ep_0010.pth", "notes.txt"]:
        (tmp_path / "ckpt" / n).write_text("")
    assert W._latest_ckpt(str(tmp_path)).endswith("ep_0010.pth")
    (tmp_path / "empty" / "ckpt").mkdir(parents=True)
    with pytest.raises(AssertionError):
        W._latest_ckpt(str(tmp_path / "empty"))


def test_load_class_map(tmp_path):
    d = tmp_path / "imagenet.json"
    d.mkdir()
    rows = [{"ori_class_id": 0, "class_id": 5, "label": "tench"}, {"ori_class_id": 1, "class_id": 2, "label": "goldfish"}]
    (d / "folder_to_id_to_label.json").write_text("\n".join(json.dumps(r) for r in rows) + "\n\n")
    to_model, labels = W.load_class_map(str(tmp_path))
    assert to_model == {0: 5, 1: 2} and labels == {5: "tench", 2: "goldfish"}


def test_rotate_static():
    z, e = torch.randn(2, 3), torch.randn(2, 3)
    assert torch.allclose(W.SE2.rotate(z, e, 0.0), z)
    assert torch.allclose(W.SE2.rotate(z, e, 90.0), e, atol=1e-6)
    out = W.SE2.rotate(z, e, torch.tensor([0.0, 90.0]))
    assert torch.allclose(out[0], z[0]) and torch.allclose(out[1], e[1], atol=1e-6)


def test_to01_from01():
    x = torch.tensor([-2.0, -1.0, 0.0, 1.0])
    assert W.SE2.to01(x).tolist() == [0.0, 0.0, 0.5, 1.0]
    assert W.SE2.from01(torch.tensor([0.0, 1.0])).tolist() == [-1.0, 1.0]


def _bare(num_classes=10, use_angle_cond=True, dec="large"):
    se2 = object.__new__(W.SE2)
    se2.num_classes, se2.null_class = num_classes, num_classes
    se2.device = torch.device("cpu")
    se2.use_angle_cond = use_angle_cond
    se2.amp_dtype = torch.bfloat16
    se2.cfg = {"vit_dec_model_size": dec}
    return se2


def test_labels_null_int_and_tensor():
    se2 = _bare()
    assert se2.labels(None, 2).tolist() == [10, 10]
    assert se2.labels(3, 2).tolist() == [3, 3]
    assert se2.labels(torch.tensor([1, 4]), 2).dtype == torch.long
    assert _bare(num_classes=0).labels(3, 2) is None


def test_alpha_in_radians_or_none():
    a = _bare()._alpha(3, 90.0)
    assert a.shape == (3, 1, 1) and torch.allclose(a, torch.full((3, 1, 1), math.pi / 2))
    assert _bare(use_angle_cond=False)._alpha(3, 90.0) is None


def test_autocast_is_noop_on_cpu_and_sampling_angle():
    with _bare().autocast():
        assert torch.ones(1).dtype == torch.float32
    assert _bare(dec="large").default_sampling_angle() == 84.0
    assert _bare(dec="base").default_sampling_angle() == 85.5


_CKPT = osp.join(W.DEFAULT_WORKSPACE, "experiments", W.MODELS["base-256"])


@pytest.mark.gpu
@pytest.mark.skipif(not osp.isdir(_CKPT), reason="SE2 base-256 checkpoint not available")
def test_real_model_encode_decode_shapes():
    pytest.importorskip("sphere")
    se2 = W.SE2("base-256", device="cuda")
    x = torch.zeros(1, 3, se2.image_size, se2.image_size, device="cuda")
    with torch.no_grad():
        z = se2.encode(x)
        y = se2.decode(z)
    assert z.shape == (1, *se2.latent_shape)
    assert z.flatten(1).norm().item() == pytest.approx(se2.radius, rel=1e-3)
    assert y.shape == x.shape
