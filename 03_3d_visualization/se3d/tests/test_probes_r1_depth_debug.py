"""
Unit tests for se3d/probes/r1_depth_debug.py (AbsRel and the dump analysis on tiny synthetic dumps).

Run: python -m pytest se3d/tests/test_probes_r1_depth_debug.py -q
"""
import numpy as np
import pytest

from se3d.probes import r1_depth_debug as D


def test_absrel_ignores_non_positive_depths():
    a = np.array([1.1, 2.0, 0.0, 5.0])
    b = np.array([1.0, 2.0, 3.0, -1.0])
    v, n = D.absrel(a, b, np.ones(4, bool))
    assert n == 2 and v == pytest.approx(0.05)
    v, n = D.absrel(a, b, np.zeros(4, bool))
    assert np.isnan(v) and n == 0


def test_main_reports_the_global_scale(tmp_path, capsys):
    gt = np.full((4, 4), 2.0, np.float32)
    known = np.zeros((4, 4), bool)
    known[:2] = True
    for az in (-30, 15):
        np.savez(tmp_path / f"az{az}.npz", d_gt=gt, d_render=gt / 2, d_new=gt / 2, known_obj=known, new=~known)
    D.main(str(tmp_path))
    out = capsys.readouterr().out
    assert "global scale (GT / ours) = 2.0000" in out
    lines = out.strip().splitlines()[2:]
    assert [l.split()[0] for l in lines] == ["15", "-30"]  # sorted by |azimuth|
    assert lines[0].split()[2:5] == ["0.5000", "0.0000", "8"]  # known: raw error 50 %, 0 after scaling
