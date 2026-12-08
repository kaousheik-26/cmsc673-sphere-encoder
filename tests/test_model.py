"""
unit tests for sphere_ir/model.py: checkpoint loading and moving images in
and out of the latent space (with the FakeModel of conftest.py).

usage:
    python -m pytest tests/test_model.py
"""

import json
import sys
import types

import torch

from sphere_ir.model import (batched, clean_state_dict, decode, encode_raw, latent, load_model, null_labels,
                             project)

F32 = torch.float32


def test_clean_state_dict_strips_every_wrapper():
    state = {"module._checkpoint_wrapped_module.blocks.0.w": 1, "encoder._orig_mod.x": 2, "plain": 3}
    assert clean_state_dict(state) == {"blocks.0.w": 1, "encoder.x": 2, "plain": 3}


def test_clean_state_dict_handles_the_checkpoint_wrapper_alone():
    # removing "module." first would leave "_checkpoint_wrapped_a"
    assert clean_state_dict({"_checkpoint_wrapped_module.a": 0}) == {"a": 0}


def test_load_model_takes_ema_weights_of_the_latest_checkpoint(tmp_path, monkeypatch):
    exp = tmp_path / "experiments" / "job"
    (exp / "ckpt").mkdir(parents=True)
    (exp / "cfg.json").write_text(json.dumps({"dtype": "float32", "image_size": 8}))
    ones, twos = torch.ones(2, 2), torch.full((2, 2), 2.0)
    torch.save({"ema_model": {"module.weight": ones, "module.bias": torch.zeros(2)}},
               exp / "ckpt" / "0001.pth")
    torch.save({"ema_model": {"module.weight": twos, "module.bias": torch.zeros(2)},
                "model": {"weight": ones, "bias": ones[0]}}, exp / "ckpt" / "0002.pth")
    builder = types.ModuleType("sphere.builder")
    builder.build_model = lambda cfg, for_train: torch.nn.Linear(2, 2)
    monkeypatch.setitem(sys.modules, "sphere.builder", builder)

    model, cfg, ptdtype = load_model(str(tmp_path), "job", "cpu")
    assert torch.equal(model.weight, twos)  # the ema weights of 0002.pth
    assert cfg.image_size == 8 and ptdtype == F32
    assert not model.training and not model.weight.requires_grad

    model, _, _ = load_model(str(tmp_path), "job", "cpu", ckpt_fname="0001.pth")
    assert torch.equal(model.weight, ones)


def test_null_labels(fake_model):
    labels = null_labels(fake_model, 3, "cpu")
    assert labels.tolist() == [102, 102, 102]


def test_encode_raw_maps_images_to_minus_one_one(fake_model, images):
    z = encode_raw(fake_model, images, F32)
    assert z.dtype == F32 and z.shape == (4, 64, 3)
    torch.testing.assert_close(z, (images * 2 - 1).flatten(2).transpose(1, 2))


def test_encode_raw_in_bfloat16_returns_rounded_float32(fake_model, images):
    z = encode_raw(fake_model, images, torch.bfloat16)
    assert z.dtype == F32
    assert torch.equal(z, z.to(torch.bfloat16).float())  # values a bfloat16 can hold


def test_latent_has_unit_norm(fake_model, images):
    z = latent(fake_model, images, F32)
    torch.testing.assert_close(z.flatten(1).norm(dim=1), torch.ones(4))


def test_decode_inverts_encode(fake_model, images):
    x = decode(fake_model, encode_raw(fake_model, images, F32), null_labels(fake_model, 4, "cpu"), F32)
    torch.testing.assert_close(x, images)


def test_decode_clamps_to_the_image_range(fake_model):
    z = torch.full((1, 64, 3), 5.0)
    assert torch.all(decode(fake_model, z, null_labels(fake_model, 1, "cpu"), F32) == 1.0)


def test_decode_noise_follows_the_global_seed(fake_model, images):
    z, labels = encode_raw(fake_model, images, F32), null_labels(fake_model, 4, "cpu")
    torch.manual_seed(0)
    a = decode(fake_model, z, labels, F32, angle=10.0)
    torch.manual_seed(0)
    b = decode(fake_model, z, labels, F32, angle=10.0)
    assert torch.equal(a, b)
    assert not torch.allclose(a, images)


def test_project_without_noise_is_identity(fake_model, images):
    x = project(fake_model, images, null_labels(fake_model, 4, "cpu"), 0.0, F32)
    torch.testing.assert_close(x, images)
    assert fake_model.calls == {"encode": 1, "spherify": 1, "decoder": 1}


def test_batched_splits_and_concatenates():
    seen = []

    def fn(x):
        seen.append(len(x))
        return x * 2

    out = batched(fn, torch.arange(10.0), bs=4)
    assert seen == [4, 4, 2]
    torch.testing.assert_close(out, torch.arange(10.0) * 2)
