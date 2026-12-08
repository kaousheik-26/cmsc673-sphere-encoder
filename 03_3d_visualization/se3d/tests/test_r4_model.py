"""
Unit tests for se3d/routes/r4_lvsm/model.py (LVSMSphere and load_lvsm).

Run: python -m pytest se3d/tests/test_r4_model.py -q
All tests use a tiny LVSMSphere (d 32, 2 layers, 64 px images) on CPU. The two tests that load the real
released LVSM checkpoint / the best R4 weights skip when those files are not on disk.
"""
import os.path as osp

import pytest
import torch

from se3d.routes.r4_lvsm.model import LVSM_CKPT, MLP, Attention, Block, LVSMSphere, RMSNorm, _tokenizer, load_lvsm

SMALL = dict(d=32, head_dim=16, n_layer=2, patch=8, image_size=64, token_dim=24, grid=4)  # r = 64 / 8 / 4 = 2
BEST_R4 = "/fs/nexus-projects/genwildsplat/vinayakg/se3d/r4_10kscene_dec/snap_s30000/model_last.pt"


def small_net():
    return LVSMSphere(**SMALL).eval()


def views(B=1, Vi=2, Vt=3, S=64):
    return torch.rand(B, Vi, 3, S, S), torch.randn(B, Vi, 6, S, S), torch.randn(B, Vt, 6, S, S)


def test_rmsnorm_gives_unit_rms():
    n = RMSNorm(16)
    y = n(torch.randn(4, 16) * 7)
    assert torch.allclose(y.pow(2).mean(-1), torch.ones(4), atol=1e-3)


def test_rmsnorm_keeps_dtype():
    assert RMSNorm(8)(torch.randn(2, 8, dtype=torch.bfloat16)).dtype == torch.bfloat16


def test_attention_shape():
    assert Attention(32, 16)(torch.randn(2, 10, 32)).shape == (2, 10, 32)


def test_attention_is_permutation_equivariant():
    # no positional encoding: permuting the tokens permutes the output in the same way
    att, x, perm = Attention(32, 16), torch.randn(1, 9, 32), torch.randperm(9)
    assert torch.allclose(att(x)[:, perm], att(x[:, perm]), atol=1e-5)


def test_mlp_shape():
    assert MLP(32)(torch.randn(3, 5, 32)).shape == (3, 5, 32)


def test_block_shape():
    assert Block(32, 16)(torch.randn(2, 7, 32)).shape == (2, 7, 32)


def test_tokenizer_patch_order_is_row_major():
    # every 8x8 patch is filled with its own index; after patchify, token k must hold patch k
    tok = _tokenizer(1, 8, 4)
    img = torch.arange(16.0).view(4, 4).repeat_interleave(8, 0).repeat_interleave(8, 1)[None, None, None]  # [1,1,1,32,32]
    patches = tok[0](img)  # Rearrange only
    assert patches.shape == (1, 16, 64)
    assert torch.equal(patches[0, :, 0], torch.arange(16.0))
    assert tok(img).shape == (1, 16, 4)


def test_tokens_per_latent_side():
    assert small_net().r == 2


def test_body_returns_only_target_tokens():
    net = small_net()
    x, r, t = views(B=2, Vt=3)
    assert net.body(x, r, t).shape == (2 * 3, (64 // 8) ** 2, 32)


def test_forward_latent_shape():
    net = small_net()
    x, r, t = views(B=2, Vt=3)
    assert net(x, r, t).shape == (2, 3, 4 * 4, 24)


def test_target_views_are_independent():
    # each target view is its own sequence: changing target 1 must not change target 0
    net = small_net()
    x, r, t = views(Vt=2)
    t2 = t.clone()
    t2[:, 1] = torch.randn_like(t2[:, 1])
    z1, z2 = net(x, r, t), net(x, r, t2)
    assert torch.allclose(z1[:, 0], z2[:, 0], atol=1e-6)
    assert not torch.allclose(z1[:, 1], z2[:, 1])


def test_latent_head_merges_2x2_token_groups(monkeypatch):
    # latent token (i, j) must depend only on body tokens (2i..2i+1, 2j..2j+1) of the 8x8 target grid
    net = small_net()
    base = torch.randn(1, 64, 32)
    monkeypatch.setattr(net, "body", lambda *a, **k: base)
    z0 = net(*views(Vt=1))
    changed = base.clone()
    changed[0, 3 * 8 + 5] += 1.0  # token row 3, col 5 -> latent row 1, col 2
    monkeypatch.setattr(net, "body", lambda *a, **k: changed)
    diff = (net(*views(Vt=1)) - z0).abs().sum(-1)[0, 0]
    assert diff.nonzero().flatten().tolist() == [1 * 4 + 2]


def test_render_pixels_shape_and_range():
    net = small_net()
    x, r, t = views(B=2, Vt=3)
    px = net.render_pixels(x, r, t)
    assert px.shape == (2, 3, 3, 64, 64)
    assert px.min() >= 0 and px.max() <= 1


def test_pixel_head_is_frozen_and_latent_head_trains():
    net = small_net()
    assert not any(p.requires_grad for p in net.pixel_head.parameters())
    assert all(p.requires_grad for p in net.latent_head.parameters())


def test_activation_checkpointing_gives_same_output():
    net = small_net()
    x, r, t = views()
    assert torch.allclose(net(x, r, t, checkpoint=True), net(x, r, t), atol=1e-6)


def _lvsm_style_ckpt(path, drop=("latent_head.",), extra=None):
    """Save a small LVSMSphere in LVSM's checkpoint layout (pixel_head -> image_token_decoder, plus a loss key)."""
    sd = {k.replace("pixel_head.", "image_token_decoder."): v for k, v in small_net().state_dict().items() if not k.startswith(drop)}
    sd["loss_computer.dummy"] = torch.zeros(1)
    sd.update(extra or {})
    torch.save({"model": sd}, path)
    return sd


def test_load_lvsm_renames_pixel_head(tmp_path):
    sd = _lvsm_style_ckpt(tmp_path / "lvsm.pt")
    net = load_lvsm(small_net(), tmp_path / "lvsm.pt")
    assert torch.equal(net.pixel_head[1].weight, sd["image_token_decoder.1.weight"])
    assert torch.equal(net.transformer_blocks[0].attn.to_qkv.weight, sd["transformer_blocks.0.attn.to_qkv.weight"])


def test_load_lvsm_rejects_unexpected_keys(tmp_path):
    _lvsm_style_ckpt(tmp_path / "lvsm.pt", extra={"something_else.weight": torch.zeros(1)})
    with pytest.raises(AssertionError):
        load_lvsm(small_net(), tmp_path / "lvsm.pt")


def test_load_lvsm_rejects_missing_body_weights(tmp_path):
    _lvsm_style_ckpt(tmp_path / "lvsm.pt", drop=("latent_head.", "transformer_blocks.1."))
    with pytest.raises(AssertionError):
        load_lvsm(small_net(), tmp_path / "lvsm.pt")


@pytest.mark.skipif(not osp.exists(LVSM_CKPT), reason="released LVSM checkpoint not on disk")
def test_released_lvsm_checkpoint_loads():
    net = load_lvsm(LVSMSphere(), LVSM_CKPT)
    assert net.r == 2 and len(net.transformer_blocks) == 24


@pytest.mark.skipif(not osp.exists(BEST_R4), reason="best R4 weights not on disk")
def test_best_r4_weights_load_strict():
    LVSMSphere().load_state_dict(torch.load(BEST_R4, map_location="cpu", weights_only=True))
