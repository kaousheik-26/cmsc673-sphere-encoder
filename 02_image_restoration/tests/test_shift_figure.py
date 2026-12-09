"""
unit tests for inverse/shift_figure.py: which methods each damage shows.

usage:
    python -m pytest tests/test_shift_figure.py
"""

import shift_figure as sf
from sphere_ir.tasks import DAMAGES


def test_methods_with_anchor_and_several_passes():
    assert sf.method_list(DAMAGES["deblur"]) == [
        ("One pass|(no anchor)", 0.0, 1), ("One anchored pass", 1000.0, 1),
        ("Recommended|(3 anchored passes)", 1000.0, 3)]


def test_methods_without_anchor_and_one_pass():
    assert sf.method_list(DAMAGES["denoise"]) == [("One pass|(no anchor)", 0.0, 1)]


def test_every_damage_starts_with_one_plain_pass():
    assert all(sf.method_list(d)[0] == ("One pass|(no anchor)", 0.0, 1) for d in DAMAGES.values())
