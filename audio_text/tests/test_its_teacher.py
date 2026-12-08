"""Unit tests for its_teacher.py (Diff: CFG noise combination, VAE decode scaling, prompt embedding, with fake
UNet / VAE / tokenizer / text encoder objects; no diffusion weights are loaded) and its_se2_zeroshot.py
(import-level constants only: its main() needs both SE2 checkpoints, CLAP, CLIP and a GPU).

Usage: python -m pytest tests/test_its_teacher.py -q   (from audio_text/)
"""
import types

import pytest
import torch

import its_teacher as T


def _diff(**attrs):
    """A Diff without running __init__ (which loads SD / Auffusion from disk)."""
    d = object.__new__(T.Diff)
    d.dev = torch.device("cpu")
    for k, v in attrs.items():
        setattr(d, k, v)
    return d


class FakeUNet:
    """Returns eps = 1 for the first (uncond) half of the batch and eps = 3 for the second (cond) half."""

    def __init__(self):
        self.calls = []

    def __call__(self, lat, t, encoder_hidden_states=None):
        self.calls.append((lat.shape, t, encoder_hidden_states.shape))
        B = lat.shape[0] // 2
        out = torch.cat([torch.ones_like(lat[:B]), 3 * torch.ones_like(lat[B:])])
        return types.SimpleNamespace(sample=out)


@pytest.mark.parametrize("scale,expected", [(0.0, 1.0), (1.0, 3.0), (10.0, 21.0), (0.5, 2.0)])
def test_noise_cfg_combination(scale, expected):
    """Diff.noise = eps_u + scale * (eps_c - eps_u)."""
    d = _diff(unet=FakeUNet())
    lat = torch.zeros(2, 4, 4, 16)
    out = d.noise(lat, 5, torch.zeros(4, 77, 8), scale)
    assert out.shape == lat.shape and torch.allclose(out, torch.full_like(lat, expected))


def test_noise_single_batched_unet_call():
    """Diff.noise calls the UNet once on cat([lat, lat]) with the 2B embeddings and the timestep."""
    u = FakeUNet(); d = _diff(unet=u)
    d.noise(torch.zeros(3, 4, 2, 2), 7, torch.zeros(6, 77, 8), 2.0)
    assert u.calls == [(torch.Size([6, 4, 2, 2]), 7, torch.Size([6, 77, 8]))]


def test_decode_scaling_and_clamp():
    """Diff.decode divides by the VAE scaling factor, maps [-1, 1] -> [0, 1] and clamps."""
    seen = {}

    def dec(z):
        seen["z"] = z
        return types.SimpleNamespace(sample=z.float())  # decoder = identity on the scaled latent

    vae = types.SimpleNamespace(config=types.SimpleNamespace(scaling_factor=0.5), decode=dec)
    d = _diff(vae=vae)
    lat = torch.tensor([[-1.0, 0.0, 0.25, 2.0]])
    out = d.decode(lat)
    assert seen["z"].dtype == torch.float16
    assert torch.allclose(out, torch.tensor([[0.0, 0.5, 0.75, 1.0]]))


def test_embed_pads_to_max_length():
    """Diff.embed tokenises with padding to model_max_length and returns the text encoder's first output."""
    seen = {}

    class Tok:
        model_max_length = 77

        def __call__(self, prompts, **kw):
            seen.update(kw, n=len(prompts))
            return types.SimpleNamespace(input_ids=torch.zeros(len(prompts), 77, dtype=torch.long))

    d = _diff(tok=Tok(), te=lambda ids: (torch.ones(ids.shape[0], ids.shape[1], 8),))
    e = d.embed(["", "a dog"])
    assert e.shape == (2, 77, 8)
    assert seen["padding"] == "max_length" and seen["max_length"] == 77 and seen["truncation"] and seen["n"] == 2


def test_model_paths_are_local_snapshots():
    """SD / AUF / CLIP point inside the local HF hub cache (offline use), not hub ids."""
    for p in (T.SD, T.AUF, T.CLIP):
        assert p.startswith(T.HUB + "/models--") and "/snapshots/" in p


def test_teacher_uses_pair_list():
    """its_teacher imports pair_list from its_pairs (pair ids = positions in pair_list())."""
    import its_pairs
    assert T.pair_list is its_pairs.pair_list


# ---------------------------------------------------------------- its_se2_zeroshot (import level)
def test_zeroshot_imports_and_shares_constants():
    """its_se2_zeroshot imports cleanly and reuses its_teacher.CLIP, its_pairs.PAIRS and textse2.ROOT."""
    import its_pairs
    import its_se2_zeroshot as Z
    import textse2
    assert Z.CLIP == T.CLIP and Z.PAIRS is its_pairs.PAIRS and Z.ROOT == textse2.ROOT
    assert callable(Z.main)


def test_zeroshot_job_list_skips_classes_without_imagenet_id():
    """The zero-shot job list (first ImageNet id per class) covers 12 of 14 classes: pigeon_coo and cough have none."""
    from its_pairs import PAIRS
    jobs = [(c, iid) for c in sorted(PAIRS) for iid in PAIRS[c][2][:1]]  # same expression as its_se2_zeroshot.main
    assert len(jobs) == 12
    assert {c for c, _ in jobs} == set(PAIRS) - {"pigeon_coo", "cough"}

