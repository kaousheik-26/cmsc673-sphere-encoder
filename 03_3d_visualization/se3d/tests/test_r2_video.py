"""
Command-line test for se3d/routes/r2_video.py (a one-off GPU demo: search + splat + video).

Run: python -m pytest se3d/tests/test_r2_video.py -q
"""
import pytest

from se3d.routes import r2_video as RV


def test_parser_defaults_and_help():
    p = RV.build_parser()
    a = p.parse_args(["--object", "x", "--out", "o"])
    assert (a.rings, a.az_step, a.steps, a.frames, a.gs_iters, a.sh_degree) == ([10.0, 40.0], 10.0, 400, 120, 6000, 0)
    with pytest.raises(SystemExit) as e:
        p.parse_args(["--help"])
    assert e.value.code == 0
