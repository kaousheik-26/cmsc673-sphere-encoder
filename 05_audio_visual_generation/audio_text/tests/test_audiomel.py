"""Unit tests for audiomel.py: constants, mel_spectrogram, to_img / from_img (mel <-> SE2 image), colour().

All inputs are tiny synthetic tensors on CPU; no data files or vocoder are touched.
Usage: python -m pytest tests/test_audiomel.py -q   (run from audio_text/)
"""
import math

import numpy as np
import pytest
import torch

import audiomel as am
from audiomel import FRAMES, LO, N_MELS, N_STRIPS, STRIP, from_img, to_img

HI = 1.5  # value used by the prep_data* scripts


@pytest.fixture
def mel():
    """Random log-mel [2, 80, 768] strictly inside (LO, HI), so nothing is clipped."""
    g = torch.Generator().manual_seed(0)
    return LO + (HI - LO) * (0.01 + 0.98 * torch.rand(2, N_MELS, FRAMES, generator=g))


def test_constants():
    """Configuration constants match the BigVGAN 22 kHz / 80-band setup and the 3-strip layout."""
    assert (am.SR, am.N_FFT, am.N_MELS, am.HOP, am.WIN, am.FMIN, am.FMAX) == (22050, 1024, 80, 256, 1024, 0, 8000)
    assert FRAMES == 768 and STRIP * N_STRIPS == FRAMES
    assert N_STRIPS * N_MELS + 16 == 256
    assert LO == pytest.approx(math.log(1e-5))
    assert am.DB == pytest.approx(20 / math.log(10))


def test_to_img_shape_and_rgb_identical(mel):
    """to_img gives [B, 3, 256, 256] with three identical (grey) channels."""
    img = to_img(mel, HI)
    assert img.shape == (2, 3, 256, 256)
    assert torch.equal(img[:, 0], img[:, 1]) and torch.equal(img[:, 1], img[:, 2])
    assert img.is_contiguous()


def test_to_img_value_range():
    """Values outside LO..HI are clipped to [0, 1]."""
    m = torch.linspace(LO - 5, HI + 5, N_MELS * FRAMES).view(N_MELS, FRAMES)
    img = to_img(m, HI)
    assert img.min() == 0 and img.max() == 1


def test_to_img_bottom_16_rows_zero(mel):
    """Rows 240-255 (below the three 80-band strips) are zero padding."""
    img = to_img(mel, HI)
    assert img[..., 240:, :].abs().sum() == 0
    assert img[..., :240, :].min() > 0  # all content rows non-zero for an unclipped mel


def test_to_img_strip_layout():
    """Frame block i lands in rows 80i..80i+79, with low frequency (mel band 0) at the bottom of each strip."""
    m = torch.full((N_MELS, FRAMES), LO)
    m[0, 0] = HI          # lowest band, first frame of strip 0
    m[N_MELS - 1, 300] = HI  # highest band, frame 300 -> strip 1, column 44
    m[5, 700] = HI        # band 5, frame 700 -> strip 2, column 188
    g = to_img(m, HI)[0]
    assert g[79, 0] == 1           # bottom row of strip 0
    assert g[80, 300 - 256] == 1   # top row of strip 1
    assert g[160 + 79 - 5, 700 - 512] == 1
    assert g.sum() == 3


@pytest.mark.parametrize("batch_shape", [(), (1,), (2, 3)])
def test_round_trip_any_leading_dims(batch_shape):
    """from_img(to_img(mel)) recovers the mel for arbitrary leading batch dims."""
    g = torch.Generator().manual_seed(1)
    m = LO + (HI - LO) * torch.rand(*batch_shape, N_MELS, FRAMES, generator=g)
    img = to_img(m, HI)
    assert img.shape == (*batch_shape, 3, 256, 256)
    back = from_img(img, HI)
    assert back.shape == m.shape
    assert torch.allclose(back, m, atol=1e-5)


def test_round_trip_clips_out_of_range():
    """Values beyond LO..HI come back clipped to the range boundaries."""
    m = torch.full((N_MELS, FRAMES), HI + 3.0)
    m[:, :10] = LO - 3.0
    back = from_img(to_img(m, HI), HI)
    assert torch.allclose(back[:, :10], torch.full_like(back[:, :10], LO), atol=1e-5)
    assert torch.allclose(back[:, 10:], torch.full_like(back[:, 10:], HI), atol=1e-5)


def test_from_img_ignores_padding_rows_and_averages_rgb():
    """from_img averages RGB, clamps to [0, 1] and ignores rows 240-255."""
    img = torch.zeros(3, 256, 256)
    img[:, 240:] = 1.0          # garbage in padding rows: must be ignored
    img[0, :240] = 1.0
    img[1, :240] = 2.0          # grey = mean(1, 2, 0) = 1 -> HI
    out = from_img(img, HI)
    assert out.shape == (N_MELS, FRAMES)
    assert torch.allclose(out, torch.full_like(out, HI), atol=1e-5)


def test_to_img_rejects_wrong_shape():
    """to_img asserts on a mel with the wrong number of frames or bands."""
    with pytest.raises(AssertionError):
        to_img(torch.zeros(N_MELS, 861), HI)
    with pytest.raises(AssertionError):
        to_img(torch.zeros(64, FRAMES), HI)


@pytest.mark.parametrize("n_samples", [256 * 20, 256 * 37 + 100])
def test_mel_spectrogram_shape_and_floor(n_samples):
    """mel_spectrogram on a short sine gives [B, 80, T // 256], finite, floored at LO."""
    t = torch.arange(n_samples) / am.SR
    y = (0.5 * torch.sin(2 * math.pi * 440 * t))[None].repeat(2, 1)
    m = am.mel_spectrogram(y)
    assert m.shape == (2, N_MELS, n_samples // am.HOP)
    assert torch.isfinite(m).all()
    assert m.min() >= LO - 1e-6


def test_mel_spectrogram_sine_peak_band_and_silence():
    """A 440 Hz sine peaks in a low mel band; silence maps to (near) the LO floor."""
    n = 256 * 32
    t = torch.arange(n) / am.SR
    y = torch.stack([0.5 * torch.sin(2 * math.pi * 440 * t), torch.zeros(n)])
    m = am.mel_spectrogram(y)
    peak = m[0].mean(-1).argmax().item()
    assert 3 <= peak <= 20  # 440 Hz is low in an 80-band 0-8 kHz mel scale
    assert m[1].max() < LO + 0.1  # silent input sits at the floor (1e-9 eps keeps it just above)
    assert "cpu" in am._cache  # filterbank cached per device


def test_colour_shape_range_and_flip():
    """colour() returns an RGB [3, 80, T] picture in [0, 1], low frequency at the bottom."""
    m = torch.full((N_MELS, 50), LO)
    m[0] = HI  # loud lowest band
    c = am.colour(m, HI)
    assert c.shape == (3, N_MELS, 50) and c.dtype == torch.float32
    assert c.min() >= 0 and c.max() <= 1
    assert c[:, -1].mean() > c[:, 0].mean()  # bright row is at the bottom
