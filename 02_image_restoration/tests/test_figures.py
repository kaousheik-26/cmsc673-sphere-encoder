"""
unit tests for sphere_ir/figures.py: tiles, the labeled figure layout and
plain grids.

usage:
    python -m pytest tests/test_figures.py
"""

import numpy as np
import pytest
import torch
from PIL import Image

from sphere_ir.figures import FOOT, HEAD, PAD, TITLE_H, draw_figure, figure_size, font, save_grid, to_pil


def solid(color, size=16):
    """a [3, size, size] image of one rgb color in [0, 1]"""
    return torch.tensor(color, dtype=torch.float32).view(3, 1, 1).expand(3, size, size).clone()


def test_font_loads():
    assert font(12).size == 12 and font(12, bold=True).size == 12


def test_to_pil_resizes_and_keeps_colors():
    im = to_pil(solid((1.0, 0.0, 0.6)), 10)
    assert im.size == (10, 10) and im.mode == "RGB"
    assert im.getpixel((5, 5)) == (255, 0, 153)


def test_figure_size():
    assert figure_size(3, 2, 100) == (3 * (100 + PAD) + PAD, TITLE_H + HEAD + 2 * (100 + FOOT + PAD) + PAD)


def test_draw_figure_places_each_tile():
    red, blue = solid((1.0, 0.0, 0.0)), solid((0.0, 0.0, 1.0))
    cols = [("Clean", torch.stack([red, red]), None, None),
            ("Fixed|(two lines)", torch.stack([blue, blue]), torch.tensor([30.0, 31.0]),
             torch.tensor([0.1, 0.2]))]
    fig = draw_figure("title", cols, ["a", "b"], tile=20)
    assert fig.size == figure_size(2, 2, 20)
    top = TITLE_H + HEAD + PAD
    assert fig.getpixel((PAD + 10, top + 10)) == (255, 0, 0)  # row 1, column 1
    assert fig.getpixel((PAD + (20 + PAD) + 10, top + 10)) == (0, 0, 255)  # row 1, column 2


@pytest.mark.parametrize("mode, side", [("crop", 4), ("resize", 4)])
def test_save_grid_dimensions(tmp_path, mode, side):
    rows = [[solid((1, 0, 0)), solid((0, 1, 0)), solid((0, 0, 1))], [solid((1, 1, 1))] * 3]
    path = tmp_path / "grid.png"
    save_grid(rows, str(path), side, mode)
    arr = np.asarray(Image.open(path))
    assert arr.shape == (2 * side, 3 * side, 3)
    assert tuple(arr[0, side]) == (0, 255, 0)  # first row, second image


def test_save_grid_crop_takes_the_center(tmp_path):
    img = torch.zeros(3, 8, 8)
    img[:, 2:6, 2:6] = 1.0  # white 4 x 4 center
    path = tmp_path / "grid.png"
    save_grid([[img]], str(path), 4, "crop")
    assert np.asarray(Image.open(path)).min() == 255
