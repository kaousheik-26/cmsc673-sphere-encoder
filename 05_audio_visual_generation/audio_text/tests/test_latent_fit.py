"""Unit tests for latent_fit.py.

latent_fit.py has no top-level helper functions: clip selection, --models parsing, the decoder wrapper dec() and the
latent optimisation are all inline in main(), which needs CUDA, LPIPS weights, BigVGAN and the dataset. What can be
tested without those: the module's imports / shared helpers, the command-line front end (defaults, help) and that
main() creates the output dir and then fails cleanly on a missing dataset before touching any model.
Usage: python -m pytest tests/test_latent_fit.py -q   (run from audio_text/)
"""
import sys

import pytest

import latent_fit
from textse2 import ROOT


def test_module_exposes_shared_helpers():
    """latent_fit uses the shared mel/image helpers, the SE2 builders, the vocoder loader and SE2's LPIPS."""
    import audiomel, evaluate, textse2
    assert latent_fit.to_img is audiomel.to_img and latent_fit.from_img is audiomel.from_img
    assert latent_fit.build is textse2.build and latent_fit.load_run is textse2.load_run
    assert latent_fit.load_vocoder is evaluate.load_vocoder
    assert latent_fit.LPIPS.__module__ == "sphere.lpips"


def test_help_lists_options_and_exits_0(monkeypatch, capsys):
    """--help exits 0 and documents all options."""
    monkeypatch.setattr(sys, "argv", ["latent_fit.py", "--help"])
    with pytest.raises(SystemExit) as e:
        latent_fit.main()
    assert e.value.code == 0
    out = capsys.readouterr().out
    for f in ("--out", "--steps", "--lr", "--batch", "--ft_ckpt", "--data", "--models", "--per_class"):
        assert f in out


def test_bad_option_type_rejected(monkeypatch, capsys):
    """A non-integer --steps is rejected by argparse with status 2."""
    monkeypatch.setattr(sys, "argv", ["latent_fit.py", "--steps", "many"])
    with pytest.raises(SystemExit) as e:
        latent_fit.main()
    assert e.value.code == 2
    assert "invalid int value" in capsys.readouterr().err


def test_main_creates_wav_dir_then_fails_on_missing_data(monkeypatch, tmp_path):
    """main() makes <out>/wav and raises FileNotFoundError when <data>/meta.json does not exist."""
    out = tmp_path / "fit"
    monkeypatch.setattr(sys, "argv", ["latent_fit.py", "--out", str(out), "--data", str(tmp_path / "nodata")])
    with pytest.raises(FileNotFoundError):
        latent_fit.main()
    assert (out / "wav").is_dir()


def test_main_reads_meta_then_mels(monkeypatch, tmp_path):
    """With a meta.json but no mels.pt, main() gets past meta parsing and fails on the missing mels file."""
    import json
    data = tmp_path / "d"
    data.mkdir()
    (data / "meta.json").write_text(json.dumps({"hi": 1.5, "clips": []}))
    monkeypatch.setattr(sys, "argv", ["latent_fit.py", "--out", str(tmp_path / "o"), "--data", str(data)])
    with pytest.raises(FileNotFoundError) as e:
        latent_fit.main()
    assert "mels.pt" in str(e.value)


def test_default_paths_under_root(monkeypatch):
    """Default --out / --data / --ft_ckpt live under the project ROOT (parsed namespace captured before any file access)."""
    import argparse
    captured = {}
    orig = argparse.ArgumentParser.parse_args

    def spy(self, *a, **k):
        ns = orig(self, *a, **k)
        captured.update(vars(ns))
        raise SystemExit(0)  # stop before any file access

    monkeypatch.setattr(argparse.ArgumentParser, "parse_args", spy)
    monkeypatch.setattr(sys, "argv", ["latent_fit.py"])
    with pytest.raises(SystemExit):
        latent_fit.main()
    assert captured["out"] == f"{ROOT}/runs/latent_fit"
    assert captured["data"] == f"{ROOT}/data25"
    assert captured["ft_ckpt"] == f"{ROOT}/runs/text25c_20k/ckpt_last.pt"
    assert (captured["steps"], captured["lr"], captured["batch"], captured["per_class"], captured["models"]) == (1000, 1e-2, 5, 1, "")
