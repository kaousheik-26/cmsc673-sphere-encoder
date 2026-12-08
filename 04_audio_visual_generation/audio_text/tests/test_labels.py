"""Unit tests for the label-checking modules: clap_embed_all.load (wav -> 10 s 48 kHz CLAP input),
verify_labels (load_clap and main on a tiny fake AudioSet table), and the import-time scripts class_pool.py and
label_stats.py, which are exec'd from their source with the fixed AudioSet dir replaced by a tmp_path holding
a few fake strong-label rows (tests/_srcfunc.run_script; the files on disk are not changed). No CLAP model is loaded.

Usage: python -m pytest tests/test_labels.py -q   (from audio_text/)
"""
import sys

import numpy as np
import pandas as pd
import pytest
import soundfile as sf
import torch

import clap_embed_all
import verify_labels
from _srcfunc import run_script

D_REAL = '"/fs/gamma-projects/audio/audio_datasets/audioset_strong"'


def _tsv(path, rows):
    pd.DataFrame(rows, columns=["segment_id", "start_time_seconds", "end_time_seconds", "label"]).to_csv(path, sep="\t", index=False)


# ---------------------------------------------------------------- clap_embed_all.load
def _wav(path, secs, sr=16000, amp=0.5, channels=1):
    w = amp * np.sin(2 * np.pi * 300 * np.arange(int(secs * sr)) / sr)
    sf.write(path, (np.stack([w] * channels, 1) if channels > 1 else w).astype(np.float32), sr)
    return str(path)


def test_load_ten_seconds_at_48k(tmp_path):
    """A 12 s 16 kHz clip -> first 10 s at 48 kHz (480000 samples), original duration and RMS."""
    a, dur, rms = clap_embed_all.load(_wav(tmp_path / "a.wav", 12))
    assert a.shape == (480000,) and a.dtype == np.float32
    assert dur == pytest.approx(12.0) and rms == pytest.approx(0.5 / np.sqrt(2), rel=1e-3)


def test_load_zero_pads_short_clip(tmp_path):
    """A 3 s clip is zero-padded to 10 s (the tail is silent)."""
    a, dur, _ = clap_embed_all.load(_wav(tmp_path / "a.wav", 3))
    assert a.shape == (480000,) and dur == pytest.approx(3.0)
    assert np.abs(a[int(3.2 * 48000):]).max() < 1e-3


def test_load_rejects_under_one_second(tmp_path):
    """Clips shorter than 1 s give audio None but still report duration and RMS."""
    a, dur, rms = clap_embed_all.load(_wav(tmp_path / "a.wav", 0.5))
    assert a is None and dur == pytest.approx(0.5) and rms > 0


def test_load_unreadable(tmp_path):
    """A missing / unreadable file gives (None, 0.0, 0.0)."""
    (tmp_path / "bad.wav").write_bytes(b"not a wav")
    assert clap_embed_all.load(str(tmp_path / "bad.wav")) == (None, 0.0, 0.0)
    assert clap_embed_all.load(str(tmp_path / "missing.wav")) == (None, 0.0, 0.0)


def test_load_downmixes_stereo(tmp_path):
    """Stereo input is averaged to mono before resampling."""
    a, _, rms = clap_embed_all.load(_wav(tmp_path / "a.wav", 2, channels=2))
    assert a.ndim == 1 and rms == pytest.approx(0.5 / np.sqrt(2), rel=1e-3)


# ---------------------------------------------------------------- verify_labels
@pytest.fixture
def clap_dir(tmp_path):
    """data/clap_all-like dir: labels rain / siren / speech (unit axes) and 3 clips with known best labels."""
    d = tmp_path / "clap"; d.mkdir()
    torch.save({"mids": ["/m/06mb1", "/m/0dgbq", "/m/09x0r"], "names": ["Rain", "Siren", "Speech"], "emb": torch.eye(3)}, d / "labels.pt")
    torch.save({"ids": ["r1", "r2"], "dir": ["audio_clips_train"] * 2, "emb": torch.tensor([[1.0, 0.2, 0.1], [0.5, 0.2, 1.0]])}, d / "audio_0.pt")
    torch.save({"ids": ["s1"], "dir": ["audio_clips_train"], "emb": torch.tensor([[0.0, 1.0, 0.5]])}, d / "audio_1.pt")
    return d


def test_verify_load_clap(clap_dir):
    """load_clap: (dir, id) -> row index across shards, concatenated embeddings, labels dict."""
    idx, emb, lab = verify_labels.load_clap(str(clap_dir))
    assert idx == {("audio_clips_train", "r1"): 0, ("audio_clips_train", "r2"): 1, ("audio_clips_train", "s1"): 2}
    assert emb.shape == (3, 3) and lab["names"] == ["Rain", "Siren", "Speech"]


def test_verify_main_ranks_and_csv(clap_dir, tmp_path, monkeypatch, capsys):
    """main(): per-clip CLAP rank of the labelled class (1 = top guess), top-3 names, other labels; CSV written."""
    import json
    aset = tmp_path / "aset"; aset.mkdir()
    _tsv(aset / "audioset_train_strong.tsv", [("r1", 0, 9, "/m/06mb1"), ("r2", 0, 9, "/m/06mb1"), ("r2", 0, 5, "/m/09x0r"),
                                              ("s1", 0, 10, "/m/0dgbq")])
    meta = {"classes": {"rain": [], "siren": []}, "clips": [
        {"id": "r1", "cls": "rain", "split": "train", "labels": ["/m/06mb1"]},
        {"id": "r2", "cls": "rain", "split": "test", "labels": ["/m/06mb1", "/m/09x0r"]},
        {"id": "s1", "cls": "siren", "split": "train", "labels": ["/m/0dgbq"]}]}
    (tmp_path / "meta.json").write_text(json.dumps(meta))
    monkeypatch.setattr(verify_labels, "D", str(aset))
    monkeypatch.setattr(sys, "argv", ["verify_labels.py", "--meta", str(tmp_path / "meta.json"), "--clap", str(clap_dir),
                                      "--out", str(tmp_path / "t.csv")])
    verify_labels.main()
    t = pd.read_csv(tmp_path / "t.csv").set_index("id")
    assert t.loc["r1", "rank"] == 1 and t.loc["r2", "rank"] == 2 and t.loc["s1", "rank"] == 1
    assert t.loc["r2", "top3"].startswith("Speech") and t.loc["r2", "others"] == "Speech"
    assert "per class" in capsys.readouterr().out


# ---------------------------------------------------------------- class_pool.py (import-time script)
@pytest.fixture
def pool_env(tmp_path, monkeypatch):
    """Fake AudioSet-strong tables + CLAP shard for class_pool; labels dog / speech / car (unit-axis text embs)."""
    aset = tmp_path / "aset"; aset.mkdir()
    _tsv(aset / "audioset_train_strong.tsv", [
        ("s1", 0, 6, "/m/dog"),                          # clean: 6 s, CLAP rank 1
        ("s2", 0, 6, "/m/dog"), ("s2", 0, 5, "/m/sp"),   # dog rejected (5 s speech); speech itself is kept
        ("s3", 0, 3, "/m/dog"),                          # too little coverage
        ("s4", 0, 10, "/m/car"),                         # CLAP rank 3 > RANK 2
        ("s5", 0, 4, "/m/dog"), ("s5", 3, 12, "/m/dog")])  # summed 13 s -> capped at 10
    _tsv(aset / "audioset_eval_strong.tsv", [("e1", 0, 8, "/m/dog")])  # no CLAP embedding -> dropped
    cd = tmp_path / "data" / "clap_all"; cd.mkdir(parents=True)
    torch.save({"mids": ["/m/dog", "/m/sp", "/m/car"], "names": ["Dog", "Speech", "Car"], "emb": torch.eye(3)}, cd / "labels.pt")
    emb = torch.tensor([[1, 0, 0], [0.5, 1, 0], [1, 0, 0], [1, 0.5, 0], [1, 0, 0]], dtype=torch.float32)
    torch.save({"ids": ["s1", "s2", "s3", "s4", "s5"], "dir": ["audio_clips_train"] * 5, "emb": emb}, cd / "audio_0.pt")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["class_pool.py", "5", "2"])
    return aset


def test_class_pool_clean_rows(pool_env, capsys):
    """Kept (clip, label) rows: coverage >= MINCOV, CLAP rank <= RANK, speech/music <= 3 s unless the label is vocal."""
    run_script("class_pool.py", {D_REAL: repr(str(pool_env))})
    ok = pd.read_csv("data/pool_cov5.0_r2.csv")
    assert set(zip(ok.segment_id, ok.label)) == {("s1", "/m/dog"), ("s2", "/m/sp"), ("s5", "/m/dog")}


def test_class_pool_coverage_capped_and_columns(pool_env, capsys):
    """Coverage is summed per (clip, label) and capped at 10 s; CSV has the documented columns."""
    run_script("class_pool.py", {D_REAL: repr(str(pool_env))})
    ok = pd.read_csv("data/pool_cov5.0_r2.csv").set_index("segment_id")
    assert ok.loc["s5", "dur"] == 10 and ok.loc["s2", "vox"] == 5 and ok.loc["s1", "r"] == 1
    assert list(ok.reset_index().columns) == ["segment_id", "label", "dur", "k", "vox", "r", "dir"]


# ---------------------------------------------------------------- label_stats.py (import-time script)
def test_label_stats_counts(tmp_path, capsys):
    """Counts downloaded clips where a label covers >= 8.5 s and the clip has <= 3 distinct labels, most first."""
    aset = tmp_path / "aset"; (aset / "audio_clips_train").mkdir(parents=True)
    for s in ("a", "b", "c", "e"):
        (aset / "audio_clips_train" / f"{s}.wav").write_bytes(b"")
    (aset / "mid_to_display_name.tsv").write_text("/m/dog\tDog\n/m/car\tCar\n")
    _tsv(aset / "audioset_train_strong.tsv", [
        ("a", 0, 9, "/m/dog"),
        ("b", 0, 10, "/m/dog"), ("b", 0, 1, "/m/x"), ("b", 0, 1, "/m/y"), ("b", 0, 1, "/m/z"),  # 4 labels
        ("c", 0, 5, "/m/dog"), ("c", 4, 9, "/m/dog"),  # 10 s summed
        ("d", 0, 10, "/m/dog"),                       # not downloaded
        ("e", 0, 9, "/m/car")])
    run_script("label_stats.py", {D_REAL: repr(str(aset))})
    lines = capsys.readouterr().out.strip().splitlines()
    assert lines == ["2 /m/dog Dog", "1 /m/car Car"]
