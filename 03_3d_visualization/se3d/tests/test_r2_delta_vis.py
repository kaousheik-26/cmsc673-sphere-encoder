"""
Unit tests for se3d/routes/r2_delta_vis.py: display order of the views and the command line.
Rendering needs a GPU, SE2 and a trained model and is not tested here.

Run: python -m pytest se3d/tests/test_r2_delta_vis.py -q
"""
from se3d.routes import r2_delta_vis as DV


def test_ring_order_puts_source_before_first_positive_turn():
    assert DV.ring_order([1, 23, 6, 18, 12]) == [18, 23, 0, 1, 6, 12]


def test_ring_order_keeps_unknown_views_last_in_given_order():
    assert DV.ring_order([30, 1, 27, 21]) == [21, 0, 1, 30, 27]


def test_parser_defaults():
    a = DV.build_parser().parse_args(["--model_dir", "m", "--part", "p", "--out", "o"])
    assert a.candidates == 12 and a.show == 3 and a.weights is None and a.targets[:3] == [1, 3, 6]
