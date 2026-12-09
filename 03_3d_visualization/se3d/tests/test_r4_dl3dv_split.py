"""
Unit tests for se3d/data/dl3dv_split.py (indoor / outdoor labels, test candidates, the split itself, CLI defaults).
CLIP labelling needs a GPU and model weights and is not tested here; labels are given directly.

Run: python -m pytest se3d/tests/test_r4_dl3dv_split.py -q
"""
import os.path as osp

from se3d.data import dl3dv_split as S


def toy(n=40, protect=10):
    order = [f"1K/s{i:03d}" for i in range(n)]
    pool = [s for i, s in enumerate(order) if i % 7 != 3]  # a few scenes are "incomplete"
    cand = S.test_candidates(order, pool, protect)
    labels = {s: {"label": ("indoor", "outdoor", "unsure")[i % 3]} for i, s in enumerate(cand)}
    return order, pool, cand, labels


def test_indoor_label_thresholds():
    assert [S.indoor_label(q) for q in (0.99, 0.951, 0.95, 0.5, 0.3, 0.29, 0.0)] == \
        ["indoor", "indoor", "unsure", "unsure", "unsure", "outdoor", "outdoor"]


def test_test_candidates_skip_protected_scenes():
    order, pool, cand, _ = toy()
    assert all(order.index(s) >= 10 for s in cand)
    assert set(cand) == {s for s in pool if order.index(s) >= 10}


def test_split_is_disjoint_and_covers_pool():
    _, pool, cand, labels = toy()
    train, test = S.split_scenes(pool, labels, cand, n_test=6)
    assert not set(train) & set(test)
    assert set(train) | set(test) == set(pool)
    assert train == [s for s in pool if s not in set(test)]  # pool order kept


def test_split_is_half_indoor_half_outdoor_from_candidates():
    _, pool, cand, labels = toy()
    _, test = S.split_scenes(pool, labels, cand, n_test=6)
    assert len(test) == 6 and set(test) <= set(cand)
    assert sorted(labels[s]["label"] for s in test) == ["indoor"] * 3 + ["outdoor"] * 3


def test_split_is_deterministic():
    _, pool, cand, labels = toy()
    assert S.split_scenes(pool, labels, cand, 6) == S.split_scenes(pool, labels, cand, 6)


def test_parser_defaults_are_unchanged():
    a = S.build_parser().parse_args([])
    assert (a.n, a.n_test, a.protect) == (10000, 250, 1050)
    assert a.out == osp.join(S.OUT, "split10k")
