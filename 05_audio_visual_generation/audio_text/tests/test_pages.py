"""Unit tests for the page / packing scripts. All of them do their work at import time on fixed result dirs, so they
are NOT imported: single helper functions are loaded from source with ast (tests/_srcfunc.load_func) and given a
tmp_path output dir, and the short its_canvas_pt.py script is exec'd with its ROOT replaced by tmp_path.
  build_compare.py   mel_pic (wav -> WebP data URI), gen_at (pick a generation-grid entry)
  build_its_page.py  media (png + wav -> webp + mp3), rank_best (best CLIP rank + CLAP rank)
  build_page.py / build_page_5c.py   media (copy / wav -> mp3, record in files), pct
  its_canvas_pt.py   packing of teacher canvases into train / test uint8 tensors

Usage: python -m pytest tests/test_pages.py -q   (from audio_text/)
"""
import base64
import io
import os.path as osp
import shutil

import numpy as np
import pytest
import soundfile as sf
import torch
from PIL import Image

from _srcfunc import load_func, run_script
from audiomel import FRAMES, LO, SR, mel_spectrogram


@pytest.fixture
def wav(tmp_path):
    """2 s 22.05 kHz tone."""
    w = 0.3 * np.sin(2 * np.pi * 500 * np.arange(2 * SR) / SR).astype(np.float32)
    p = tmp_path / "x.wav"; sf.write(p, w, SR)
    return str(p)


@pytest.fixture
def png(tmp_path):
    """Grey 256 x 1024 canvas with a bright last 32 columns (to see the crop)."""
    a = np.full((256, 1024), 50, np.uint8); a[:, 992:] = 255
    p = tmp_path / "c.png"; Image.fromarray(a).save(p)
    return str(p)


# ---------------------------------------------------------------- build_compare
@pytest.fixture(scope="module")
def mel_pic():
    ns = dict(sf=sf, torch=torch, np=np, Image=Image, io=io, base64=base64, mel_spectrogram=mel_spectrogram,
              FRAMES=FRAMES, LO=LO, HI=1.5)
    return load_func("build_compare.py", "mel_pic", ns)


def test_mel_pic_webp_data_uri(mel_pic, wav):
    """mel_pic returns a base64 WebP data URI of a 768 x 120 RGB picture."""
    uri = mel_pic(wav)
    assert uri.startswith("data:image/webp;base64,")
    im = Image.open(io.BytesIO(base64.b64decode(uri.split(",", 1)[1])))
    assert im.format == "WEBP" and im.size == (768, 120) and im.mode == "RGB"


def test_mel_pic_stereo_and_silence(mel_pic, tmp_path):
    """Stereo input is averaged; digital silence maps to the darkest magma colour (near black)."""
    p = tmp_path / "s.wav"; sf.write(p, np.zeros((SR, 2), np.float32), SR)
    im = np.asarray(Image.open(io.BytesIO(base64.b64decode(mel_pic(str(p)).split(",", 1)[1]))))
    assert im.mean() < 20


@pytest.fixture(scope="module")
def gen_at():
    return load_func("build_compare.py", "gen_at")


def test_gen_at_cfg_key(gen_at):
    """gen_at picks the entry with matching steps and cfg (latent-DiT runs)."""
    r = {"generation": [{"steps": 50, "cfg": 1.0, "id": 0}, {"steps": 50, "cfg": 3.0, "id": 1}, {"steps": 20, "cfg": 3.0, "id": 2}]}
    assert gen_at(r, 50, 3.0)["id"] == 1 and gen_at(r, 20, 3.0)["id"] == 2


def test_gen_at_cfg_deg_key(gen_at):
    """With key='cfg_deg' (SE2-sampler runs), and as fallback when 'cfg' is missing, cfg_deg is matched."""
    r = {"generation": [{"steps": 4, "cfg_deg": 2.0, "id": 0}, {"steps": 4, "cfg_deg": 4.0, "id": 1}]}
    assert gen_at(r, 4, 4.0, "cfg_deg")["id"] == 1
    assert gen_at(r, 4, 2.0)["id"] == 0


def test_gen_at_missing_raises(gen_at):
    """No matching entry raises StopIteration."""
    with pytest.raises(StopIteration):
        gen_at({"generation": [{"steps": 50, "cfg": 3.0}]}, 50, 5.0)


# ---------------------------------------------------------------- build_its_page
def _its_media(out):
    (out / "m").mkdir(parents=True, exist_ok=True)
    return load_func("build_its_page.py", "media", {"Image": Image, "sf": sf, "OUT": str(out)})


def test_its_media_crops_and_converts(tmp_path, png, wav):
    """media(): canvas -> m/<name>.webp cropped to 992 x 256 (bright band removed), wav -> m/<name>.mp3."""
    out = tmp_path / "page"
    r = _its_media(out)(png, wav, "t_train_dog")
    assert r == {"img": "m/t_train_dog.webp", "audio": "m/t_train_dog.mp3"}
    im = Image.open(out / r["img"])
    assert im.size == (992, 256) and np.asarray(im).max() < 100
    w, sr = sf.read(out / r["audio"])
    assert sr == SR and abs(len(w) - 2 * SR) < 0.05 * SR


def test_its_media_no_crop(tmp_path, png, wav):
    """crop=False keeps the full 1024-px width."""
    out = tmp_path / "page"
    r = _its_media(out)(png, wav, "z", crop=False)
    assert Image.open(out / r["img"]).size == (1024, 256)


@pytest.fixture(scope="module")
def rank_best():
    return load_func("build_its_page.py", "rank_best", {"np": np})


def test_rank_best_sum_of_ranks(rank_best):
    """rank_best minimises CLIP rank + CLAP rank (a row best on neither can win); ties go to the first row."""
    sc = [(0.30, 0.0), (0.29, 0.40), (0.10, 0.50), (0.05, 0.10)]  # rank sums 0+3, 1+1, 2+0, 3+2
    assert rank_best([dict(k=i, clip=c, clap=s) for i, (c, s) in enumerate(sc)])["k"] == 1


def test_rank_best_clear_winner(rank_best):
    """A row best on both scores wins."""
    rows = [dict(k=i, clip=c, clap=s) for i, (c, s) in enumerate([(0.1, 0.1), (0.4, 0.5), (0.2, 0.3)])]
    assert rank_best(rows)["k"] == 1


def test_rank_best_single_row(rank_best):
    """A single row is returned as is."""
    r = dict(clip=0.0, clap=0.0)
    assert rank_best([r]) is r


# ---------------------------------------------------------------- build_page / build_page_5c
@pytest.mark.parametrize("module", ["build_page.py", "build_page_5c.py"])
@pytest.mark.parametrize("x,s", [(0.0, "0%"), (0.5, "50%"), (0.987, "99%"), (1.0, "100%")])
def test_pct(module, x, s):
    """pct(): fraction -> whole-number percent string."""
    assert load_func(module, "pct")(x) == s


def _page_media(module, tmp_path):
    root = tmp_path / "root"; out = root / "page" / "run"
    (out / "a").mkdir(parents=True); (out / "i").mkdir()
    files = {}
    f = load_func(module, "media", {"sf": sf, "shutil": shutil, "osp": osp, "out": str(out), "ROOT": str(root), "files": files})
    return f, out, files


def test_build_page_media_image_copy(tmp_path, png):
    """build_page.media(src, 'i') copies the file to i/ and records served path -> path relative to ROOT."""
    f, out, files = _page_media("build_page.py", tmp_path)
    assert f(png, "i") == "i/c.png" and osp.exists(out / "i" / "c.png")
    assert files == {"i/c.png": "page/run/i/c.png"}


def test_build_page_media_wav_to_mp3(tmp_path, wav):
    """build_page.media(src, 'a') converts the wav to a/<name>.mp3."""
    f, out, files = _page_media("build_page.py", tmp_path)
    assert f(wav, "a") == "a/x.mp3"
    assert sf.info(str(out / "a" / "x.mp3")).format == "MP3" and files["a/x.mp3"] == "page/run/a/x.mp3"


def test_build_page_5c_media_copies_verbatim(tmp_path, wav):
    """build_page_5c.media copies every kind unchanged (wavs stay wavs)."""
    f, out, files = _page_media("build_page_5c.py", tmp_path)
    assert f(wav, "a") == "a/x.wav" and files == {"a/x.wav": "page/run/a/x.wav"}
    assert open(out / "a" / "x.wav", "rb").read() == open(wav, "rb").read()


# ---------------------------------------------------------------- its_canvas_pt.py (import-time script)
def test_its_canvas_pt_packs_train_and_test(tmp_path, capsys):
    """Canvases of pair ids < 84 go to 'train', ids >= 84 to 'test', in pair-id then file order, as uint8 [N, 256, 1024]."""
    vals = {(0, 0): 10, (0, 1): 11, (5, 0): 20, (84, 0): 30, (97, 0): 40}
    for (pid, k), v in vals.items():
        d = tmp_path / "its_data" / f"pair{pid:03d}"; d.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.full((256, 1024), v, np.uint8)).save(d / f"{k:03d}.png")
    run_script("its_canvas_pt.py", {'ROOT = "/fs/gamma-projects/audio/kajayaku/sphere_encoder_2/se2_audio_text"': f"ROOT = {str(tmp_path)!r}"})
    out = torch.load(tmp_path / "its_canvas.pt")
    assert out["train"].dtype == torch.uint8 and out["train"].shape == (3, 256, 1024) and out["test"].shape == (2, 256, 1024)
    assert out["train"][:, 0, 0].tolist() == [10, 11, 20] and out["test"][:, 0, 0].tolist() == [30, 40]
