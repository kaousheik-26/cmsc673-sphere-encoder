"""
unit tests for inverse/make_figure.py: column labels and the command line.

usage:
    python -m pytest tests/test_make_figure.py
"""

import pytest

import make_figure as mf
from sphere_ir.tasks import DAMAGES


@pytest.mark.parametrize("k, text", [(1, "1 pass"), (3, "3 passes")])
def test_plural(k, text):
    assert mf.plural(k) == text


def test_method_columns_with_undo():
    loop, anchored = {1: "l1", 3: "l3"}, {1: "a1", 3: "a3"}
    cols = mf.method_columns(DAMAGES["dehaze"], "y", "u", loop, anchored, [1, 3], 25.0)
    assert [label for label, _ in cols] == [
        "Degraded", "Undo haze|(no model)", "Loop, 1 pass|(no anchor)", "Loop, 3 passes|(no anchor)",
        "Anchored, 1 pass|(data weight 25)", "Anchored, 3 passes|(data weight 25)"]
    assert [img for _, img in cols] == ["y", "u", "l1", "l3", "a1", "a3"]


def test_method_columns_without_undo():
    cols = mf.method_columns(DAMAGES["deblur"], "y", None, {5: "l"}, {5: "a"}, [5], 1000.0)
    assert [label for label, _ in cols][:2] == ["Degraded", "Loop, 5 passes|(no anchor)"]
    assert len(cols) == 3


def test_arguments_default_to_the_figure_setting():
    args = mf.get_args(["--task", "deblur"])
    assert args.level is None and args.mu is None and args.passes is None
    assert args.num_images == 10


def test_task_is_required():
    with pytest.raises(SystemExit):
        mf.get_args([])
