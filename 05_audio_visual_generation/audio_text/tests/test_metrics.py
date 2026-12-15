"""Unit tests for the metric helpers of its_eval2.py and ev_metrics.py:
fd() (Frechet distance, both copies), and the helpers nested in their main() functions, loaded on their own with
ast (tests/_srcfunc.py): its_eval2 summarise() / seamfix() and ev_metrics stats(). No model is loaded.

Usage: python -m pytest tests/test_metrics.py -q   (from audio_text/)
"""
import numpy as np
import pytest
import torch

import ev_metrics
import its_eval2
from _srcfunc import load_func

FDS = [its_eval2.fd, ev_metrics.fd]
# scipy >= 1.16 deprecates sqrtm(disp=...); tiny test sets give singular covariances (sqrtm warns, result still fine)
pytestmark = [pytest.mark.filterwarnings("ignore:The `disp` argument is deprecated"),
              pytest.mark.filterwarnings("ignore:Matrix is singular")]


@pytest.fixture
def emb():
    rng = np.random.default_rng(0)
    return rng.normal(size=(200, 6))


# ---------------------------------------------------------------- fd
@pytest.mark.parametrize("fd", FDS, ids=["its_eval2", "ev_metrics"])
def test_fd_identical_sets_zero(fd, emb):
    """FD of a set with itself is ~0."""
    assert abs(fd(emb, emb)) < 1e-6


@pytest.mark.parametrize("fd", FDS, ids=["its_eval2", "ev_metrics"])
def test_fd_mean_shift_equals_squared_norm(fd, emb):
    """Shifting a set by d (same covariance) gives FD = |d|^2."""
    d = np.array([1.0, -2.0, 0.5, 0, 0, 3.0])
    assert fd(emb, emb + d) == pytest.approx((d ** 2).sum(), rel=1e-6)


@pytest.mark.parametrize("fd", FDS, ids=["its_eval2", "ev_metrics"])
def test_fd_symmetric(fd, emb):
    """fd(a, b) == fd(b, a) up to sqrtm round-off."""
    b = np.random.default_rng(1).normal(loc=0.3, scale=1.5, size=(150, 6))
    assert fd(emb, b) == pytest.approx(fd(b, emb), rel=1e-6)


@pytest.mark.parametrize("fd", FDS, ids=["its_eval2", "ev_metrics"])
def test_fd_positive_for_different_cov(fd, emb):
    """Different spread (same mean) gives a clearly positive FD."""
    assert fd(emb, emb * 3.0) > 1.0


@pytest.mark.parametrize("fd", FDS, ids=["its_eval2", "ev_metrics"])
def test_fd_returns_python_float_and_accepts_lists(fd):
    """Inputs may be nested lists / float32; output is a Python float."""
    a = np.random.default_rng(2).normal(size=(30, 3)).astype(np.float32)
    out = fd(a.tolist(), a + 1)
    assert isinstance(out, float) and out == pytest.approx(3.0, rel=1e-4)


def test_fd_implementations_agree(emb):
    """its_eval2.fd and ev_metrics.fd give the same value on finite inputs."""
    b = emb[:100] * 0.7 + 0.2
    assert its_eval2.fd(emb, b) == pytest.approx(ev_metrics.fd(emb, b), rel=1e-9)


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_its_eval2_fd_nonfinite_is_nan(emb, bad):
    """its_eval2.fd returns NaN (without calling sqrtm) when a set has a NaN / inf entry."""
    b = emb.copy(); b[3, 2] = bad
    assert np.isnan(its_eval2.fd(emb, b)) and np.isnan(its_eval2.fd(b, emb))


# ---------------------------------------------------------------- its_eval2.summarise (nested in main)
@pytest.fixture(scope="module")
def summarise():
    return load_func("its_eval2.py", "summarise", {"np": np, "fd": its_eval2.fd})


def _row(split, clip, clap, ca, sa, seed):
    r = np.random.default_rng(seed)
    return dict(split=split, clip=np.array(clip), clap=np.array(clap), clip_acc=np.array(ca, float),
                clap_acc=np.array(sa, float), ie=r.normal(size=(len(clip), 4)), ae=r.normal(size=(len(clip), 4)))


@pytest.fixture
def per_pair():
    return [_row("seen", [0.3, 0.1], [0.5, 0.2], [1, 0], [1, 1], 0),
            _row("held_out", [0.2, 0.4], [0.1, 0.3], [0, 1], [1, 0], 1)]


def test_summarise_means_per_split(summarise, per_pair):
    """clip / clap / accuracies are sample means within each split and over 'all'."""
    out = summarise(per_pair)
    assert set(out) == {"seen", "held_out", "all"}
    assert out["seen"]["clip"] == pytest.approx(0.2) and out["held_out"]["clap"] == pytest.approx(0.2)
    assert out["all"]["clip_acc"] == pytest.approx(0.5) and out["all"]["n"] == 4


def test_summarise_both_acc(summarise, per_pair):
    """both_acc counts samples right for CLIP and CLAP at once."""
    out = summarise(per_pair)
    assert out["seen"]["both_acc"] == pytest.approx(0.5)      # sample 0 only
    assert out["held_out"]["both_acc"] == pytest.approx(0.0)  # never both


def test_summarise_best_of_n(summarise, per_pair):
    """best_of_n picks per pair the sample with the smallest CLIP rank + CLAP rank."""
    out = summarise(per_pair)
    assert out["seen"]["best_of_n"]["clip"] == pytest.approx(0.3)      # sample 0 best on both
    assert out["seen"]["best_of_n"]["both_acc"] == pytest.approx(1.0)
    assert out["held_out"]["best_of_n"]["clip"] == pytest.approx(0.4)  # sample 1 best on both


def test_summarise_fd_only_with_teacher(summarise, per_pair):
    """FD keys appear only when teacher embeddings are given; FD to the same embeddings is ~0."""
    assert "fd_clap_to_teacher" not in summarise(per_pair)["all"]
    tea = {sp: {k: np.concatenate([r[k] for r in per_pair if sp == "all" or r["split"] == sp]) for k in ("ae", "ie")}
           for sp in ("seen", "held_out", "all")}
    out = summarise(per_pair, tea)
    assert abs(out["all"]["fd_clap_to_teacher"]) < 1e-6 and abs(out["all"]["fd_clip_to_teacher"]) < 1e-6


# ---------------------------------------------------------------- its_eval2.seamfix (nested in main)
def _seamfix(dec):
    return load_func("its_eval2.py", "seamfix", {"torch": torch, "m": None, "dev": "cpu",
                                                 "enc": lambda m, x: x, "dec": dec})


def test_seamfix_identity_autoencoder_keeps_canvas():
    """With a perfect (identity) SE2 the seam fix returns the canvas unchanged, same shape."""
    torch.manual_seed(0)
    c = torch.rand(2, 256, 1024)
    out = _seamfix(lambda m, z: z)(c)
    assert out.shape == c.shape and torch.allclose(out, c, atol=1e-6)


def test_seamfix_blend_weights():
    """With a decoder that outputs 0: weight 1 at each seam, 0.5 at 32 px off, 0 beyond 64 px."""
    c = torch.ones(1, 256, 1024)
    out = _seamfix(lambda m, z: torch.zeros_like(z))(c)[0, 0]
    for s in (256, 512, 768):
        assert out[s] == pytest.approx(0.0) and out[s + 32] == pytest.approx(0.5) and out[s - 32] == pytest.approx(0.5)
    assert torch.all(out[:192] == 1) and torch.all(out[833:] == 1) and out[384] == 1


# ---------------------------------------------------------------- ev_metrics.stats (nested in main)
def test_ev_metrics_stats():
    """stats(): mean cosine with the own class text and argmax accuracy over the class texts."""
    ct = torch.eye(3)  # 3 class texts = unit axes
    stats = load_func("ev_metrics.py", "stats", {"torch": torch, "cls_text": {"k": ct}})
    emb = torch.tensor([[1.0, 0, 0], [0, 0.6, 0.8], [0, 0.8, 0.6]])
    lab = torch.tensor([0, 2, 1])
    out = stats(emb, lab, "k")
    assert out["clap"] == pytest.approx((1.0 + 0.8 + 0.8) / 3)
    assert out["clap_acc"] == pytest.approx(1.0)
    assert stats(emb, torch.tensor([1, 1, 2]), "k")["clap_acc"] == pytest.approx(0.0)
