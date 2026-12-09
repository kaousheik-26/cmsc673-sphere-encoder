"""
unit tests for baselines/compare.py: the 256px settings, strength labels,
averaging the per-image rows and the command line.

usage:
    python -m pytest tests/test_compare.py
"""

import pytest

from baselines import compare
from sphere_ir.tasks import STUDIED, severity


def test_settings_cover_the_studied_damages():
    assert set(compare.SETTINGS) == set(STUDIED)


@pytest.mark.parametrize("task", STUDIED)
def test_setting_strengths_go_mild_to_heavy_inside_the_random_range(task):
    s = compare.SETTINGS[task]
    mild, heavy = s["levels"]
    assert severity(task, mild) < severity(task, heavy)
    lo, hi = s["random"]
    assert all(lo <= lv <= hi for lv in s["levels"])


def test_every_shown_method_has_a_label():
    assert set(compare.METHODS) | {"degraded"} <= set(compare.LABELS)


@pytest.mark.parametrize("task, level, text", [("denoise", 0.5, "std 0.5"), ("deblur", 6.0, "6px"),
                                               ("dehaze", 0.1, "10%"), ("overexpose", 4.0, "x4")])
def test_strength_text(task, level, text):
    assert compare.strength_text(task, level) == text


def test_summarize_averages_per_task_level_and_method():
    rows = [{"task": "deblur", "level": 6.0, "method": "loop", "psnr": p, "ssim": 0.5, "lpips": lp}
            for p, lp in [(20.0, 0.2), (22.0, 0.4)]]
    rows.append({"task": "deblur", "level": 2.0, "method": "loop", "psnr": 30.0, "ssim": 0.9, "lpips": 0.1})
    s = compare.summarize(rows, {"loop": 5}, {"loop": [1.0, 3.0]}, {"deblur": "blur"})
    assert s["nfe"] == {"loop": 5} and s["seconds_per_image"] == {"loop": 2.0}
    assert s["instructir_routed_to"] == {"deblur": "blur"}
    assert s["results"]["deblur"]["6.0"]["loop"] == {"psnr": 21.0, "ssim": 0.5, "lpips": pytest.approx(0.3),
                                                     "n": 2}
    assert s["results"]["deblur"]["2.0"]["loop"]["n"] == 1


def test_default_arguments():
    args = compare.get_args([])
    assert args.tasks == list(STUDIED) and args.job_dir == "sphere2-large-flowers-256px"
