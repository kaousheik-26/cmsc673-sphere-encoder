"""
unit tests for sphere_ir/tasks.py: the damage table and the strength helpers.

usage:
    python -m pytest tests/test_tasks.py
"""

import pytest

from sphere_ir.tasks import DAMAGES, STUDIED, heaviest, severity, strength_groups


def test_every_damage_is_keyed_by_its_id():
    assert all(key == d.id for key, d in DAMAGES.items())


def test_studied_damages_are_known():
    assert set(STUDIED) <= set(DAMAGES)
    assert "underexpose" not in STUDIED


@pytest.mark.parametrize("task", list(DAMAGES))
def test_figure_strength_is_an_analysis_strength(task):
    assert DAMAGES[task].figure.level in DAMAGES[task].levels


@pytest.mark.parametrize("task", list(DAMAGES))
def test_levels_are_listed_mild_to_heavy(task):
    sev = [severity(task, lv) for lv in DAMAGES[task].levels]
    assert sev == sorted(sev)


def test_severity_flips_for_transmission_and_dark_factor():
    assert severity("dehaze", 0.1) > severity("dehaze", 0.5)
    assert severity("underexpose", 0.05) > severity("underexpose", 0.15)
    assert severity("deblur", 12) > severity("deblur", 2)
    assert severity("overexpose", 4) > severity("overexpose", 1.5)


@pytest.mark.parametrize("task, expected", [("deblur", 12.0), ("denoise", 0.5), ("dehaze", 0.1),
                                            ("underexpose", 0.05), ("overexpose", 4.0)])
def test_heaviest(task, expected):
    assert heaviest(task) == expected


def test_strength_groups_split_into_sorted_thirds():
    levels = [0.4, 0.1, 0.3, 0.2, 0.5, 0.15]
    groups = strength_groups("denoise", levels)
    assert groups["all"] == [1, 5, 3, 2, 0, 4]  # mild to heavy
    assert groups["mild"] + groups["medium"] + groups["heavy"] == groups["all"]
    assert [len(groups[g]) for g in ("mild", "medium", "heavy")] == [2, 2, 2]


def test_strength_groups_order_haze_by_transmission():
    groups = strength_groups("dehaze", [0.1, 0.5, 0.3])
    assert groups["all"] == [1, 2, 0]  # 0.5 is the mildest haze


def test_labels():
    assert DAMAGES["deblur"].label(12.0) == "12px"
    assert DAMAGES["dehaze"].label(0.1) == "10%"
    assert DAMAGES["overexpose"].label_fine(2.345) == "x2.3"
    assert DAMAGES["denoise"].label_fine(0.1234) == "0.12"


def test_title_fills_level_and_noise():
    assert DAMAGES["deblur"].title(12) == "Deblurring (Gaussian blur std 12px)"
    assert DAMAGES["dehaze"].title(0.1).endswith("keeps 10% of the image, + noise 0.02)")
    assert DAMAGES["overexpose"].title(4, noise=0.05).endswith("+ noise 0.05)")


def test_undo_name_only_where_a_formula_exists():
    assert {t for t, d in DAMAGES.items() if d.undo_name} == {"dehaze", "underexpose", "overexpose"}
