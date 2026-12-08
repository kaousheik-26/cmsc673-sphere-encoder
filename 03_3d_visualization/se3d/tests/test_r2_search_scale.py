"""
Unit tests for se3d/routes/r2_search_scale.py: object filtering and camera stacking, and the
command line. The search itself needs a GPU, SE2 and LPIPS weights.

Run: python -m pytest se3d/tests/test_r2_search_scale.py -q
"""
import json

import numpy as np

from se3d.routes import r2_search_scale as SS


def make_obj(path, n_frames):
    path.mkdir()
    if n_frames:
        frames = [{"w2c": (np.eye(4) * (i + 1)).tolist(), **({"K": (np.eye(3) * 7).tolist()} if i == 2 else {})}
                  for i in range(n_frames)]
        json.dump({"K": np.eye(3).tolist(), "frames": frames}, open(path / "cameras.json", "w"))
    return str(path)


def test_select_objects_skips_missing_and_short_and_stacks_cameras(tmp_path):
    objs = [make_obj(tmp_path / "a", 4), make_obj(tmp_path / "b", 0), make_obj(tmp_path / "c", 2)]
    keep, W, K = SS.select_objects(objs, [2, 3])
    assert keep == [objs[0]]
    assert W[0].shape == (3, 4, 4) and W[0][1, 0, 0] == 3.0
    assert K[0][0, 0, 0] == 1.0 and K[0][1, 0, 0] == 7.0  # per-frame K overrides the shared K


def test_parser_defaults():
    a = SS.build_parser().parse_args(["--list", "l", "--part", "0", "--n_parts", "2", "--out", "o"])
    assert a.targets == [1, 3, 6, 23, 21, 18] and (a.steps, a.mu, a.batch) == (150, 1.0, 16)
