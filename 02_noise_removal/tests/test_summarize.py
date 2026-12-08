"""
unit tests for inverse/summarize.py: reading summaries, building the page's
data and replacing its data blocks.

usage:
    python -m pytest tests/test_summarize.py
"""

import csv
import json

import pytest

import summarize as sm


def write_summary(path, rows):
    """a run_inverse.py style summary.csv from (level, config, step, psnr, ssim, lpips) rows"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["task", "level", "config", "step", "n", "psnr", "ssim", "lpips"])
        for level, config, step, p, s, lp in rows:
            w.writerow(["deblur", level, config, step, 32, p, s, lp])


ROWS = [(4.0, "degraded", 0, 20.0, 0.5, 0.40), (4.0, "clean-recon", 0, 30.0, 0.9, 0.05),
        (4.0, "10x5|mu=0", 1, 21.0, 0.6, 0.30), (4.0, "10x5|mu=0", 3, 22.0, 0.6, 0.35),
        (4.0, "10x5|mu=1000", 1, 23.0, 0.7, 0.25), (4.0, "10x5|mu=1000", 3, 24.0, 0.7, 0.20),
        (12.0, "degraded", 0, 15.0, 0.3, 0.60),
        (12.0, "10x5|mu=0", 1, 16.0, 0.4, 0.50), (12.0, "10x5|mu=1000", 1, 17.0, 0.4, 0.45)]


@pytest.fixture
def summary_csv(tmp_path):
    """a small summary.csv on disk"""
    path = tmp_path / "summary.csv"
    write_summary(path, ROWS)
    return path


def test_read_summary(summary_csv):
    s = sm.read_summary(str(summary_csv))
    assert sorted(s) == [4.0, 12.0]
    assert s[4.0]["10x5|mu=1000"][3] == (24.0, 0.7, 0.20, 32)


def test_point_rounds():
    assert sm.point((21.23456, 0.61234, 0.31234, 32), 3) == {"step": 3, "psnr": 21.23, "ssim": 0.612,
                                                              "lpips": 0.312}


@pytest.mark.parametrize("config, mu", [("10x5|mu=25", 25.0), ("10x20|mu=0", 0.0), ("degraded", None),
                                        ("clean-recon", None)])
def test_mu_of(config, mu):
    assert sm.mu_of(config) == mu


def test_level_block(summary_csv):
    block = sm.level_block(sm.read_summary(str(summary_csv))[4.0])
    assert block["n"] == 32 and block["degraded"]["psnr"] == 20.0
    assert "undo" not in block
    assert sorted(block["curves"]) == ["0", "1000"]
    assert [p["step"] for p in block["curves"]["1000"]] == [1, 3]


def test_level_block_with_undo():
    configs = {"degraded": {0: (20.0, 0.5, 0.4, 8)}, "undo-no-model": {1: (25.0, 0.8, 0.1, 8)}}
    assert sm.level_block(configs)["undo"]["psnr"] == 25.0


def test_best_and_anchor_helps(summary_csv):
    s = sm.read_summary(str(summary_csv))
    task = {"mu": 1000.0, "levels": [sm.level_block(s[lv]) for lv in (4.0, 12.0)]}
    assert sm.best(task["levels"][0]["curves"]["0"])["step"] == 1
    assert sm.anchor_helps(task)
    task["levels"][1]["curves"]["1000"][0]["lpips"] = 0.9
    assert not sm.anchor_helps(task)


@pytest.mark.parametrize("x, out", [(12.0, 12), (0.5, 0.5), (1000.0, 1000), (0.05, 0.05)])
def test_compact(x, out):
    assert sm.compact(x) == out and type(sm.compact(x)) is type(out)


def test_fmt():
    assert sm.fmt({"psnr": 21.26, "lpips": 0.1234}) == "21.3 / 0.123"


def test_task_data(tmp_path):
    root = tmp_path / "root"
    write_summary(root / "analysis" / "deblur" / "summary.csv", ROWS)
    write_summary(root / sm.FIGURES["deblur"][1] / "summary.csv", ROWS)
    data = sm.task_data(str(root), "deblur")
    assert data["id"] == "deblur" and data["figure"] == sm.FIGURES["deblur"][0]
    assert [lv["level"] for lv in data["levels"]] == [4.0, 12.0]  # mild to heavy
    assert data["figure_metrics"]["degraded"]["psnr"] == 15.0  # the 12px run


def test_replace_data_blocks():
    html = ('<p>x</p><script id="a" type="application/json">old</script>'
            '<script id="b" type="application/json">\n{"k": 1}\n</script>')
    out = sm.replace_data_blocks(html, [("a", {"v": 1}), ("b", [1, 2])])
    assert '<script id="a" type="application/json">{"v":1}</script>' in out
    assert '<script id="b" type="application/json">[1,2]</script>' in out
    assert out.startswith("<p>x</p>")


def test_replace_data_blocks_keeps_backslashes():
    html = '<script id="a" type="application/json"></script>'
    out = sm.replace_data_blocks(html, [("a", {"t": "a\\1"})])
    assert json.loads(out.split(">", 1)[1].rsplit("<", 1)[0]) == {"t": "a\\1"}


def test_replace_data_blocks_missing_block():
    with pytest.raises(ValueError):
        sm.replace_data_blocks("<p></p>", [("a", {})])
