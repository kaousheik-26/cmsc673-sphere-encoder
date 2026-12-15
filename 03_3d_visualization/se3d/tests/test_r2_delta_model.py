"""
Unit tests for se3d/routes/r2_delta_model.py: the seeded object split and the command line.
Training needs a GPU, SE2 and the latent cache and is not tested here.

Run: python -m pytest se3d/tests/test_r2_delta_model.py -q
"""
from se3d.routes import r2_delta_model as DM


def test_split_objects_is_a_seeded_partition():
    te, tr = DM.split_objects(30, 5)
    assert len(te) == 5 and sorted(te + tr) == list(range(30))
    assert DM.split_objects(30, 5) == (te, tr)


def test_split_objects_overfit_one():
    te, tr = DM.split_objects(30, 5, overfit_one=True)
    assert te == tr and len(tr) == 1 and tr[0] == DM.split_objects(30, 5)[1][0]


def test_parser_defaults():
    a = DM.build_parser().parse_args(["--out", "o"])
    assert (a.target, a.steps, a.batch, a.lr, a.n_test, a.val_every) == ("zstar", 4000, 4, 3e-4, 40, 250)
    assert not a.overfit_one and a.img_weight == 0.0
