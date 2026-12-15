"""
Unit tests for the helpers of se3d/routes/r4_lvsm/train.py (CLI defaults, scene filter, optimiser groups,
activation checkpointing, losses, cached target latents). The training loop itself needs GPUs and real data
and is not tested here.

Run: python -m pytest se3d/tests/test_r4_train.py -q
"""
import torch
import torch.nn as nn

from se3d.routes.r4_lvsm import model as M
from se3d.routes.r4_lvsm import train as T

SMALL = dict(d=32, head_dim=16, n_layer=2, patch=8, image_size=64, token_dim=24, grid=4)


def test_parser_defaults_are_unchanged():
    a = T.build_parser().parse_args(["--out", "x"])
    assert (a.data, a.n_tgt, a.min_gap, a.max_gap, a.batch, a.steps) == ("local", 4, 30, 60, 2, 20000)
    assert (a.lr, a.lr_head, a.lr_dec, a.img_weight, a.tok_weight, a.a_max) == (1e-4, 1e-3, 1e-5, 1.0, 1.0, 0.0)
    assert (a.tok_target, a.val_every, a.frame_stride, a.train_decoder, a.resume) == ("enc", 1000, 1, False, False)


def test_lvsm_ckpt_is_reexported():
    assert T.LVSM_CKPT == M.LVSM_CKPT


def test_drop_short_scenes():
    scenes = [{"id": "a", "c2w": torch.zeros(31, 4, 4)}, {"id": "b", "c2w": torch.zeros(30, 4, 4)}]
    kept, short = T.drop_short_scenes(scenes, max_gap=30)
    assert [s["id"] for s in kept] == ["a"] and short == ["b"]


def test_param_groups_layout():
    net = M.LVSMSphere(**SMALL)
    g = T.param_groups(net, 1e-4, 1e-3)
    assert [x["lr"] for x in g] == [1e-4, 1e-4, 1e-3, 1e-3]
    assert [x["weight_decay"] for x in g] == [0.05, 0.0, 0.05, 0.0]
    head = {id(p) for p in net.latent_head.parameters()}
    assert all(id(p) not in head for x in g[:2] for p in x["params"])
    assert all(id(p) in head for x in g[2:] for p in x["params"])
    assert all(p.dim() > 1 for p in g[0]["params"] + g[2]["params"])
    assert all(p.dim() <= 1 for p in g[1]["params"] + g[3]["params"])


def test_param_groups_cover_trainable_params_once_and_skip_pixel_head():
    net = M.LVSMSphere(**SMALL)
    ids = [id(p) for x in T.param_groups(net, 1e-4, 1e-3) for p in x["params"]]
    assert len(ids) == len(set(ids))
    assert set(ids) == {id(p) for p in net.parameters() if p.requires_grad}
    assert not set(ids) & {id(p) for p in net.pixel_head.parameters()}


def test_checkpoint_blocks_keeps_outputs_and_grads():
    torch.manual_seed(0)
    plain = nn.ModuleList([M.Block(16, 8) for _ in range(2)])
    ckpt = nn.ModuleList([M.Block(16, 8) for _ in range(2)])
    ckpt.load_state_dict(plain.state_dict())
    T.checkpoint_blocks(ckpt)
    x = torch.randn(2, 5, 16)
    outs = []
    for blocks in (plain, ckpt):
        y = x
        for b in blocks:
            y = b(y)
        y.square().sum().backward()
        outs.append((y.detach(), blocks[0].attn.to_qkv.weight.grad.clone()))
    assert torch.allclose(outs[0][0], outs[1][0], atol=1e-6) and torch.allclose(outs[0][1], outs[1][1], atol=1e-6)


def test_checkpoint_blocks_wraps_each_block_separately():
    blocks = nn.ModuleList([nn.Linear(4, 4), nn.Linear(4, 4)])
    x = torch.randn(3, 4)
    ref = [b(x) for b in blocks]
    T.checkpoint_blocks(blocks)
    assert all(torch.allclose(b(x), r) for b, r in zip(blocks, ref))


def test_token_loss_zero_for_identical_latents():
    z = torch.randn(2, 16, 8)
    assert T.token_loss(z, z).abs() < 1e-6


def test_token_loss_value():
    z, y = torch.randn(2, 16, 8), torch.randn(2, 16, 8)
    expect = nn.functional.smooth_l1_loss(z, y, beta=0.1) + 1 - nn.functional.cosine_similarity(z, y, dim=-1).mean()
    assert torch.allclose(T.token_loss(z, y), expect)


def test_image_loss_is_lpips_plus_l1_with_signed_inputs():
    seen = {}

    def fake_lpips(a, b):  # records the value range the network gets
        seen["min"] = min(a.min().item(), b.min().item())
        return torch.full((a.shape[0], 1, 1, 1), 0.25)

    xh, gt = torch.zeros(2, 3, 4, 4), torch.ones(2, 3, 4, 4)
    assert torch.isclose(T.image_loss(fake_lpips, xh, gt), torch.tensor(1.25))
    assert seen["min"] == -1.0  # [0, 1] images reach LPIPS as [-1, 1]


def test_target_latents_follow_batch_order():
    scenes = [{"z": torch.arange(10.0)[:, None, None].expand(10, 2, 3)}, {"z": 100 + torch.arange(10.0)[:, None, None].expand(10, 2, 3)}]
    b = {"scene": torch.tensor([1, 0]), "frames": torch.tensor([[0, 9, 3, 4], [0, 9, 7, 2]])}
    out = T.target_latents(scenes, b, "z")
    assert out.shape == (4, 2, 3) and out[:, 0, 0].tolist() == [103, 104, 7, 2]
