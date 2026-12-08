"""Command-line checks for every SE3D entry point (se3d/routes/r5_se3d/*.py, se3d/train/ft_decoder_obj.py): --help must
work without a GPU, data or weights. Run: python -m pytest se3d/tests/test_se3d_cli.py -q"""
import importlib

import pytest

MODULES = ["train", "sample", "scoreboard", "gs_consistency", "show", "render_picked", "merge_shards", "kid_dino", "textmatch", "pick_best"]


@pytest.mark.parametrize("name", MODULES)
def test_help(name, capsys):
    mod = importlib.import_module(f"se3d.routes.r5_se3d.{name}")
    with pytest.raises(SystemExit) as e:
        mod.main(["--help"])
    assert e.value.code == 0 and "usage" in capsys.readouterr().out


def test_ft_decoder_help(capsys):
    from se3d.train.ft_decoder_obj import main
    with pytest.raises(SystemExit) as e:
        main(["--help"])
    assert e.value.code == 0 and "--max_angle" in capsys.readouterr().out
