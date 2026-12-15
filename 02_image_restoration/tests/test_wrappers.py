"""
unit tests for baselines/wrappers.py: importing each repository in isolation,
and DA-CLIP's input preparation. loading the real models needs their
repositories and weights, so it is checked by running compare.py instead.

usage:
    python -m pytest tests/test_wrappers.py
"""

import sys

import pytest
import torch

from baselines.wrappers import DACLIP, INSTRUCTIR_TASKS, isolated


@pytest.fixture
def repo(tmp_path):
    """a fake repository with a top-level package named like the real ones"""
    pkg = tmp_path / "models"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("NAME = 'fake repo'\n")
    (pkg / "net.py").write_text("VALUE = 42\n")
    return tmp_path


def test_isolated_imports_then_forgets(repo):
    saved_path = list(sys.path)

    def build():
        from models.net import VALUE
        return VALUE

    assert isolated([str(repo)], {"models"}, build) == 42
    assert sys.path == saved_path
    assert not any(m == "models" or m.startswith("models.") for m in sys.modules)


def test_isolated_cleans_up_after_an_error(repo):
    saved_path = list(sys.path)

    def build():
        import models  # noqa: F401
        raise RuntimeError("weights missing")

    with pytest.raises(RuntimeError):
        isolated([str(repo)], {"models"}, build)
    assert sys.path == saved_path and "models" not in sys.modules


def test_instructir_has_seven_tasks():
    assert len(INSTRUCTIR_TASKS) == 7 and INSTRUCTIR_TASKS[:2] == ["noise", "blur"]


def test_daclip_clip_input():
    dc = DACLIP.__new__(DACLIP)  # skip loading the model
    dc.mean = torch.tensor(DACLIP.CLIP_MEAN).view(1, 3, 1, 1)
    dc.std = torch.tensor(DACLIP.CLIP_STD).view(1, 3, 1, 1)
    y = torch.full((2, 3, 256, 256), 0.5)
    c = dc.clip_input(y)
    assert c.shape == (2, 3, 224, 224)
    torch.testing.assert_close(c[:, :, 0, 0], ((0.5 - dc.mean) / dc.std).view(1, 3).expand(2, 3))
