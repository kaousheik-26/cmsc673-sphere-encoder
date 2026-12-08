"""
Unit tests for se3d/routes/r3_adapter/train.py (losses, options, dataset set-up, one step).

Run:  python -m pytest se3d/tests/test_r3_train.py -q
SE2 is replaced by the weight-free FakeSE2 (se3d/tests/r3_fakes.py); no GPU is needed.
"""
from types import SimpleNamespace

import pytest
import torch

from se3d.routes.r3_adapter.train import (
    build_datasets, build_parser, encode_views, selection_score, split_objects, step_loss, token_loss, weighted_mean,
)
from se3d.tests.r3_fakes import FakeSE2, orbit_cams, tiny_adapter, tiny_K
from se3d.tests.test_r3_data import make_object

# step_loss always asks for CUDA autocast; on a CPU-only machine torch disables it with a warning
pytestmark = pytest.mark.filterwarnings("ignore:User provided device_type of 'cuda'")


def _args(tmp_path, *extra):
    return build_parser().parse_args(["--out", str(tmp_path / "out"), "--root", str(tmp_path / "r"), *extra])


def _batch(B=2, V=4):
    return {"x": torch.rand(B, V, 3, 8, 8),
            "K": tiny_K()[None, None].expand(B, V, 3, 3).clone(),
            "w2c": orbit_cams([30 * v for v in range(V)])[None].expand(B, V, 4, 4).clone()}


# ---------------------------------------------------------------- token_loss
def test_token_loss_zero_for_identical_tokens():
    t = torch.randn(2, 3, 4, 8)
    loss, cos = token_loss(t, t)
    assert loss.item() == pytest.approx(0.0, abs=1e-6) and cos.item() == pytest.approx(0.0, abs=1e-6)


def test_token_loss_hand_value_parallel_tokens():
    # pred = 2 tgt with tgt entries +-1: cosine term 0; |diff| = 1 > beta -> SmoothL1 = 1 - beta/2 = 0.95
    tgt = torch.tensor([[1.0, -1.0], [-1.0, 1.0]])
    loss, cos = token_loss(2 * tgt, tgt)
    assert cos.item() == pytest.approx(0.0, abs=1e-6)
    assert loss.item() == pytest.approx(0.95)


def test_token_loss_orthogonal_tokens_have_cos_term_one():
    loss, cos = token_loss(torch.tensor([[1.0, 0.0]]), torch.tensor([[0.0, 1.0]]))
    assert cos.item() == pytest.approx(1.0)
    assert loss.item() == pytest.approx(1.0 + 0.95)


# ---------------------------------------------------------------- options
def test_parser_defaults_are_unchanged(tmp_path):
    a = build_parser().parse_args(["--out", "x"])
    assert (a.root, a.n_objects, a.n_val, a.stage, a.steps, a.batch) == (
        "/fs/nexus-scratch/vinayakg/se3d/data/objaverse_ccby", 1000, 50, 1, 20000, 8)
    assert (a.arch, a.width, a.depth, a.heads, a.lr, a.a_max, a.a_min) == ("transformer", 512, 8, 8, 3e-4, 40.0, 0.0)
    assert (a.img_weight, a.tok_weight, a.l2_weight, a.val_alphas, a.cam_norm) == (1.0, 1.0, 0.0, [0, 20], "all_views")
    assert not (a.no_prope or a.resume or a.all_views or a.save_best or a.train_decoder)


def test_parser_requires_out():
    with pytest.raises(SystemExit):
        build_parser().parse_args([])


def test_parser_accepts_best_run_config_keys():
    import json
    import os
    cfg = "/fs/nexus-scratch/vinayakg/se3d/ckpt/BEST_adapter60M_s2/config.json"
    if not os.path.exists(cfg):
        pytest.skip("best run config not on disk")
    saved = set(json.load(open(cfg))["args"])
    assert saved == set(vars(build_parser().parse_args(["--out", "x"])))


# ---------------------------------------------------------------- datasets
def test_split_objects(tmp_path):
    for n in "abcde":
        make_object(tmp_path, n)
    assert split_objects(str(tmp_path), 2, 2) == (["a", "b"], ["c", "d"])


def test_build_datasets_default_split(tmp_path):
    for n in "abcd":
        make_object(tmp_path / "r", n)
    args = _args(tmp_path, "--n_val", "1", "--n_objects", "2")
    val, tr = split_objects(args.root, args.n_val, args.n_objects)
    ds, vds, unseen = build_datasets(args, tr, val)
    assert ds.objs == ["b", "c"] and vds.objs == ["a"] and vds.deterministic and unseen is None


def test_build_datasets_train_list_all_views(tmp_path):
    for n in "abc":
        make_object(tmp_path / "r", n)
    lst = tmp_path / "list.txt"
    lst.write_text("a\n\nc\n")
    args = _args(tmp_path, "--train_list", str(lst), "--all_views", "--batch", "2")
    ds, vds, _ = build_datasets(args, [], [])
    assert args.train_objects == ["a", "c"] and ds.objs == ["a", "c"]
    assert len(ds) == 100 and ds.src_views is None  # max(n objects, batch * 50)
    assert len(vds) == 16 and vds.deterministic


def test_build_datasets_holds_out_views_of_training_objects(tmp_path):
    make_object(tmp_path / "r", "a", n_views=12)
    args = _args(tmp_path, "--train_objects", "a")
    ds, vds, _ = build_datasets(args, [], [])
    assert vds.tgt_views == [3, 10]
    assert ds.src_views == ds.tgt_views == [v for v in range(12) if v not in (3, 10)]
    assert vds.n_tgt == 2  # min(n_tgt, number of held-out views)


def test_build_datasets_overfit_object(tmp_path):
    make_object(tmp_path / "r", "a", n_views=8)
    args = _args(tmp_path, "--overfit_object", "a")
    ds, _, _ = build_datasets(args, [], [])
    assert args.train_objects == ["a"] and ds.objs == ["a"]


def test_build_datasets_unseen_validation(tmp_path):
    make_object(tmp_path / "r", "a")
    for n in ("u1", "u2"):
        make_object(tmp_path / "v", n)
    args = _args(tmp_path, "--n_val", "0", "--val_root", str(tmp_path / "v"))
    _, _, unseen = build_datasets(args, ["a"], [])
    assert unseen.objs == ["u1", "u2"] and len(unseen) == 2 and unseen.seed == 321


# ---------------------------------------------------------------- one training step
def test_encode_views_shape_and_no_grad():
    x = torch.rand(2, 3, 3, 8, 8, requires_grad=True)
    tok = encode_views(FakeSE2(), x)
    assert tok.shape == (2, 3, 4, 8) and not tok.requires_grad


def _step_args(**kw):
    a = dict(n_src=1, stage=1, a_min=0.0, a_max=40.0, l2_weight=0.0, tok_weight=1.0, img_weight=1.0)
    a.update(kw)
    return SimpleNamespace(**a)


def test_step_loss_stage1_identity_adapter_matches_copy_baseline():
    loss, logs = step_loss(FakeSE2(), tiny_adapter(), _batch(), _step_args())
    assert set(logs) == {"tok_loss", "tok_cos", "copy_cos"}
    assert logs["tok_cos"] == pytest.approx(logs["copy_cos"], abs=1e-5)
    assert loss.item() == pytest.approx(logs["tok_loss"])


def test_step_loss_stage1_gradient_reaches_adapter():
    net = tiny_adapter()
    loss, _ = step_loss(FakeSE2(), net, _batch(), _step_args())
    loss.backward()
    assert net.head.weight.grad.abs().sum() > 0


def test_step_loss_stage2_combines_token_and_image_loss():
    lp = lambda a, b: (a - b).abs().mean((1, 2, 3))  # stand-in for LPIPS, per image
    se2, net, batch = FakeSE2(), tiny_adapter(), _batch()
    loss, logs = step_loss(se2, net, batch, _step_args(stage=2, tok_weight=0.3, img_weight=3.0), lp)
    assert "img_loss" in logs and logs["img_loss"] > 0
    assert loss.item() == pytest.approx(0.3 * logs["tok_loss"] + 3.0 * logs["img_loss"], rel=1e-5)


def test_step_loss_stage2_l2_term_increases_image_loss():
    lp = lambda a, b: (a - b).abs().mean((1, 2, 3))
    se2, net, batch = FakeSE2(), tiny_adapter(), _batch()
    torch.manual_seed(1)
    _, base = step_loss(se2, net, batch, _step_args(stage=2), lp)
    torch.manual_seed(1)
    _, with_l2 = step_loss(se2, net, batch, _step_args(stage=2, l2_weight=1.0), lp)
    assert with_l2["img_loss"] > base["img_loss"]


# ---------------------------------------------------------------- validation helpers
def test_weighted_mean_weights_by_batch_size():
    assert weighted_mean({"l": [(1.0, 3), (4.0, 1)]}) == {"l": pytest.approx(1.75)}


def test_selection_score_prefers_unseen_set():
    val = {"lpips_a0": 0.1, "lpips_a20": 0.05, "unseen_lpips_a0": 0.3, "unseen_lpips_a20": 0.2}
    assert selection_score(val, [0, 20], unseen=True) == 0.2
    assert selection_score(val, [0, 20], unseen=False) == 0.05
