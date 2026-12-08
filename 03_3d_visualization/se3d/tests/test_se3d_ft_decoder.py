"""Unit tests for se3d/train/ft_decoder_obj.py (SE2 decoder fine-tune): lr schedule and the view dataset. CPU.
Run: python -m pytest se3d/tests/test_se3d_ft_decoder.py -q"""
import math

from se3d.tests.se3d_fakes import make_object
from se3d.train.ft_decoder_obj import VIEWS, Views, lr_at


def test_lr_schedule():
    kw = dict(lr=2e-5, min_lr=2e-6, warmup=500, steps=20000)
    assert lr_at(0, **kw) == 0.0 and math.isclose(lr_at(250, **kw), 1e-5)
    assert math.isclose(lr_at(500, **kw), 2e-5) and math.isclose(lr_at(20000, **kw), 2e-6)


def test_views_dataset(tmp_path):
    d = make_object(tmp_path, views=VIEWS)
    two = Views([d], seed=0)[0]
    assert two.shape == (2, 3, 16, 16)
    ids = sorted(round(v * 255) for v in two[:, 1, 8, 8].tolist())  # view id is in the green channel
    assert len(set(ids)) == 2 and set(ids) <= set(VIEWS)
    allv = Views([d], seed=0, allv=True)[0]
    assert allv.shape == (12, 3, 16, 16) and [round(v * 255) for v in allv[:, 1, 8, 8].tolist()] == VIEWS
