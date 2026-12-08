"""
unit tests for inverse/run_inverse.py: config names, picking the best config,
summarizing and writing results, and the command line.

usage:
    python -m pytest tests/test_run_inverse.py
"""

import csv

import pytest

import run_inverse as ri
from sphere_ir.tasks import DAMAGES


def scores(psnr, lpips, n=2):
    """a summary entry: per-image lists of each metric"""
    return {"psnr": [psnr] * n, "ssim": [0.5] * n, "lpips": [lpips] * n}


@pytest.fixture
def summary():
    """two configs scored at passes 1 and 5, plus the model ceiling"""
    return {
        ("deblur", 4.0, "10x5|mu=0", 1): scores(20.0, 0.30),
        ("deblur", 4.0, "10x5|mu=0", 5): scores(21.0, 0.25),
        ("deblur", 4.0, "10x5|mu=1000", 1): scores(22.0, 0.20),
        ("deblur", 4.0, "10x5|mu=1000", 5): scores(23.0, 0.28),  # worse at the end
        ("deblur", 4.0, "clean-recon", 0): scores(30.0, 0.05),
        ("deblur", 8.0, "10x5|mu=0", 5): scores(18.0, 0.40),
    }


def test_config_name():
    assert ri.config_name("10x5", 25.0) == "10x5|mu=25"
    assert ri.config_name("0", 0.5) == "0|mu=0.5"


def test_best_final_config_uses_the_last_pass_and_skips_the_ceiling(summary):
    best, final = ri.best_final_config(summary, "deblur", 4.0)
    assert best == "10x5|mu=0"  # 0.25 at pass 5 beats 0.28
    assert set(final) == {"10x5|mu=0", "10x5|mu=1000"}
    assert final["10x5|mu=1000"]["psnr"] == [23.0, 23.0]


def test_summary_rows_are_sorted_means(summary):
    rows = ri.summary_rows(summary)
    assert len(rows) == len(summary)
    assert [r[:4] for r in rows] == sorted(r[:4] for r in rows)
    assert rows[0] == ["deblur", 4.0, "10x5|mu=0", 1, 2, 20.0, 0.5, pytest.approx(0.30)]


def test_write_results(tmp_path, summary):
    rows = [{"task": "deblur", "level": 4.0, "image": "a", "psnr": 20.0}]
    ri.write_results(str(tmp_path), rows, summary)
    with open(tmp_path / "metrics.csv") as f:
        assert list(csv.DictReader(f))[0]["image"] == "a"
    with open(tmp_path / "summary.csv") as f:
        lines = list(csv.reader(f))
    assert lines[0] == ["task", "level", "config", "step", "n", "psnr", "ssim", "lpips"]
    assert lines[1] == ["deblur", "4.0", "10x5|mu=0", "1", "2", "20.000", "0.5000", "0.3000"]
    md = (tmp_path / "summary.md").read_text().splitlines()
    assert md[0].startswith("| task |") and len(md) == 2 + len(summary)


def test_default_arguments():
    args = ri.get_args([])
    assert args.tasks == list(DAMAGES)
    assert args.levels is None  # each task's own analysis strengths
    assert args.schedules == ri.DEFAULT_SCHEDULES and args.mus == [0.0, 1.0]


def test_arguments_parse():
    args = ri.get_args(["--tasks", "dehaze", "--levels", "0.1", "0.3", "--mus", "0", "25", "--init", "y"])
    assert args.tasks == ["dehaze"] and args.levels == [0.1, 0.3] and args.mus == [0.0, 25.0]
    assert args.init == "y"


def test_unknown_task_is_rejected():
    with pytest.raises(SystemExit):
        ri.get_args(["--tasks", "deraining"])
