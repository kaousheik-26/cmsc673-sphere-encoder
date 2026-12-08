"""Unit tests for the top-level pieces of evaluate.py and eval_latent.py.

Both scripts keep almost all logic (mel_err, mel_psnr, clap_acc, nn_dist, vocode, ...) as closures inside main(),
which needs CUDA, BigVGAN, CLAP and the dataset, so those closures cannot be unit-tested in isolation.
What is tested: evaluate.load_vocoder (with a fake `bigvgan` module: no weights are read), the BIGVGAN snapshot
constant, and the command-line front end of both main()s (required flags, help text, output-dir creation before the
first data access).
Usage: python -m pytest tests/test_eval_helpers.py -q   (run from audio_text/)
"""
import sys
import types

import pytest
import torch

import eval_latent
import evaluate
from textse2 import ROOT


def test_bigvgan_path_is_local_snapshot():
    """BIGVGAN points to the local HF snapshot of the 22 kHz / 80-band / 256x vocoder under ROOT."""
    assert evaluate.BIGVGAN.startswith(f"{ROOT}/hf/hub/")
    assert "bigvgan_v2_22khz_80band_fmax8k_256x" in evaluate.BIGVGAN and "/snapshots/" in evaluate.BIGVGAN


def test_load_vocoder_offline_and_prepared(monkeypatch):
    """load_vocoder loads from the local snapshot only, without CUDA kernels, removes weight norm, eval + to(dev)."""
    log = {}

    class FakeVoc(torch.nn.Module):
        def remove_weight_norm(self):
            log["rwn"] = True

        def to(self, dev):
            log["dev"] = dev
            return self

    class FakeBigVGAN:
        @staticmethod
        def _from_pretrained(**kw):
            log["kw"] = kw
            return FakeVoc().train()

    monkeypatch.setitem(sys.modules, "bigvgan", types.SimpleNamespace(BigVGAN=FakeBigVGAN))
    monkeypatch.setattr(sys, "path", list(sys.path))  # load_vocoder appends to sys.path; undo afterwards
    v = evaluate.load_vocoder("cpu")
    assert log["kw"]["model_id"] == evaluate.BIGVGAN
    assert log["kw"]["local_files_only"] is True and log["kw"]["use_cuda_kernel"] is False
    assert log["kw"]["force_download"] is False
    assert log["rwn"] and log["dev"] == "cpu" and not v.training
    assert sys.path[-1] == f"{ROOT}/BigVGAN"


@pytest.mark.parametrize("mod", [evaluate, eval_latent])
@pytest.mark.parametrize("argv", [[], ["--ckpt", "c.pt"], ["--out", "o"]])
def test_main_requires_ckpt_and_out(monkeypatch, capsys, mod, argv):
    """main() exits with argparse status 2 unless both --ckpt and --out are given."""
    monkeypatch.setattr(sys, "argv", ["prog"] + argv)
    with pytest.raises(SystemExit) as e:
        mod.main()
    assert e.value.code == 2
    assert "required" in capsys.readouterr().err


@pytest.mark.parametrize("mod,flags", [(evaluate, ["--n", "--steps", "--cfg", "--use_ema", "--save_wav_n"]),
                                       (eval_latent, ["--n", "--steps", "--cfg", "--main", "--save_wav_n"])])
def test_main_help_lists_options(monkeypatch, capsys, mod, flags):
    """--help exits 0 and documents every grid / sampling option."""
    monkeypatch.setattr(sys, "argv", ["prog", "--help"])
    with pytest.raises(SystemExit) as e:
        mod.main()
    assert e.value.code == 0
    out = capsys.readouterr().out
    assert all(f in out for f in flags)


@pytest.mark.parametrize("mod", [evaluate, eval_latent])
def test_main_creates_output_dirs_then_fails_on_missing_ckpt(monkeypatch, tmp_path, mod):
    """main() creates <out>/wav and <out>/img, then raises FileNotFoundError for a missing checkpoint (no GPU used)."""
    out = tmp_path / "ev"
    monkeypatch.setattr(sys, "argv", ["prog", "--ckpt", str(tmp_path / "missing.pt"), "--out", str(out)])
    with pytest.raises(FileNotFoundError):
        mod.main()
    assert (out / "wav").is_dir() and (out / "img").is_dir()


def test_eval_latent_imports_shared_helpers():
    """eval_latent reuses the vocoder loader of evaluate and the Frozen SE2 wrapper of train_latent."""
    import train_latent
    assert eval_latent.load_vocoder is evaluate.load_vocoder
    assert eval_latent.Frozen is train_latent.Frozen
