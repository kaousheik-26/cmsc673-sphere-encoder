"""
Unit tests for se3d/routes/r3_adapter/orbit.py (camera re-expression, batched view
prediction, video frame layout).

Run:  python -m pytest se3d/tests/test_r3_orbit.py -q
SE2 is replaced by the weight-free FakeSE2 (se3d/tests/r3_fakes.py); no GPU is needed.
"""
import numpy as np
import torch

from se3d.geometry.cameras import orbit_w2c
from se3d.routes.r3_adapter.orbit import build_parser, predict_views, side_by_side_frame, to_source_frame
from se3d.tests.r3_fakes import FakeSE2, orbit_cams, tiny_adapter, tiny_K


# ---------------------------------------------------------------- to_source_frame
def test_to_source_frame_source_is_identity():
    W = orbit_w2c(70, 20, 1.5)
    assert np.allclose(to_source_frame(W, np.linalg.inv(W), 0.5), np.eye(4))


def test_to_source_frame_scales_translation_only():
    Ws, Wt = orbit_w2c(0, 20, 1.5), orbit_w2c(90, 20, 1.5)
    raw = Wt @ np.linalg.inv(Ws)
    r = to_source_frame(Wt, np.linalg.inv(Ws), 3.0)
    assert np.allclose(r[:3, :3], raw[:3, :3]) and np.allclose(r[:3, 3], 3.0 * raw[:3, 3])


def test_to_source_frame_does_not_modify_inputs():
    Ws, Wt = orbit_w2c(0, 20, 1.5), orbit_w2c(90, 20, 1.5)
    Wt0 = Wt.copy()
    to_source_frame(Wt, np.linalg.inv(Ws), 3.0)
    assert np.array_equal(Wt, Wt0)


# ---------------------------------------------------------------- predict_views
def _predict_inputs(n_tgt=5):
    se2 = FakeSE2()
    net = tiny_adapter()
    torch.nn.init.normal_(net.head.weight, std=0.1)
    tok = se2.encode_tokens(torch.rand(1, 3, 8, 8) * 2 - 1)
    K = tiny_K()
    w_tgt = orbit_cams([20 * i for i in range(n_tgt)])
    e = se2.sample_noise(1, torch.Generator().manual_seed(0))
    return se2, net, tok, K, torch.eye(4), K, w_tgt, e


def test_predict_views_shape_and_range():
    out = predict_views(*_predict_inputs(5), alpha=10.0)
    assert out.shape == (5, 3, 8, 8) and out.min() >= 0 and out.max() <= 1


def test_predict_views_chunks_are_independent():
    # target views of one chunk attend to each other, so a view depends only on its own chunk
    se2, net, tok, K, w_src, _, w_tgt, e = _predict_inputs(5)
    full = predict_views(se2, net, tok, K, w_src, K, w_tgt, e, alpha=10.0, chunk=2)
    tail = predict_views(se2, net, tok, K, w_src, K, w_tgt[2:], e, alpha=10.0, chunk=2)
    assert torch.allclose(full[2:], tail, atol=1e-6)


def test_predict_views_chunk_size_changes_the_result():
    # documents why the scripts keep chunk=8: joint attention couples the views of a chunk
    args = _predict_inputs(5)
    assert not torch.allclose(predict_views(*args, alpha=10.0, chunk=8), predict_views(*args, alpha=10.0, chunk=1))


def test_predict_views_identity_adapter_at_alpha0_decodes_the_source():
    se2, net, tok, K, w_src, _, w_tgt, e = _predict_inputs(3)
    torch.nn.init.zeros_(net.head.weight)  # identity adapter: every target = the source tokens
    out = predict_views(se2, net, tok, K, w_src, K, w_tgt, e, alpha=0.0)
    ref = se2.to01(se2.decode(se2.spherify(tok), None, 0.0))
    assert torch.allclose(out, ref.expand(3, -1, -1, -1), atol=1e-6)


# ---------------------------------------------------------------- video frame
def test_side_by_side_frame_layout():
    gt, pred = torch.zeros(3, 16, 16), torch.ones(3, 16, 16)
    f = side_by_side_frame(gt, pred, size=16)
    assert f.shape == (16 + 28, 2 * 16 + 8, 3) and f.dtype == np.uint8
    assert (f[28:, :16] == 0).all()          # true view on the left
    assert (f[28:, 24:] == 255).all()        # prediction on the right


def test_parser_defaults_are_unchanged():
    a = build_parser().parse_args(["--object", "o", "--adapter", "a.pt", "--out", "x"])
    assert (a.root, a.alpha, a.elev, a.src_view) == ("/fs/nexus-scratch/vinayakg/se3d/data/overfit", 10.0, 20.0, 0)
