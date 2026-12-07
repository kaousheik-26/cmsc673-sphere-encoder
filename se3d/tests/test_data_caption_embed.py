"""
Unit tests for se3d/data/caption_embed.py (CLI defaults and the batched embedding loop).
A tiny fake tokenizer / text model stands in for CLIP, so no weights are needed.

Run: python -m pytest se3d/tests/test_data_caption_embed.py -q
"""
import types

import torch

from se3d.data import caption_embed as C


class _Batch(dict):
    def to(self, dev):
        return self


class FakeTok:
    def __call__(self, texts, **kw):
        assert kw["max_length"] == 77 and kw["padding"] == "max_length"
        return _Batch(input_ids=torch.tensor([[float(len(t)), 1.0] for t in texts]))


class FakeTE(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = torch.nn.Linear(2, 6)

    def forward(self, input_ids):
        return types.SimpleNamespace(text_embeds=self.lin(input_ids))


def test_parser_defaults_are_unchanged():
    a = C.build_parser().parse_args(["--captions", "c.json", "--out", "o.npz"])
    assert (a.model, a.batch) == ("openai/clip-vit-large-patch14", 512)


def test_embed_captions_sorts_names_and_normalises():
    caps = {"b": "two words", "a": "x", "c": "a longer caption"}
    names, emb = C.embed_captions(caps, FakeTok(), FakeTE(), batch=2, dev="cpu")
    assert names == ["a", "b", "c"]
    assert emb.shape == (3, 6) and emb.dtype == torch.float16
    assert torch.allclose(emb.float().norm(dim=-1), torch.ones(3), atol=1e-3)


def test_embed_captions_does_not_depend_on_batch_size():
    caps = {f"o{i}": "w" * (i + 1) for i in range(7)}
    te = FakeTE()
    _, e1 = C.embed_captions(caps, FakeTok(), te, batch=1, dev="cpu")
    _, e7 = C.embed_captions(caps, FakeTok(), te, batch=7, dev="cpu")
    assert torch.equal(e1, e7)
