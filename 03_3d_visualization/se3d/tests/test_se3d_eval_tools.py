"""Unit tests for the SE3D evaluation tools: merge_shards.py, kid_dino.py, textmatch.py, pick_best.py
(se3d/routes/r5_se3d/). CPU, no model downloads (CLIP is replaced by a fake).
Run: python -m pytest se3d/tests/test_se3d_eval_tools.py -q"""
import json
import types

import numpy as np
import torch
import torch.nn.functional as F

from se3d.routes.r5_se3d.kid_dino import kid_x1000
from se3d.routes.r5_se3d.merge_shards import interleave, merge
from se3d.routes.r5_se3d.pick_best import select_best
from se3d.routes.r5_se3d.textmatch import clip_image_embed, retrieval_scores


def test_interleave_restores_order():
    assert interleave([[0, 3, 6], [1, 4], [2, 5]]) == list(range(7))


def test_merge_writes_original_order(tmp_path):
    base = str(tmp_path / "row")
    for k in range(2):
        d = tmp_path / f"row_sh{k}of2"; d.mkdir()
        items = [k, k + 2]
        torch.save({"x": torch.tensor(items).view(2, 1), "spec": "cond:3:A", "ckpt": "c.pt"}, d / "samples.pt")
        json.dump({"spec": "cond:3:A", "ckpt": "c.pt", "tau": 0.5, "objects": [{"seed": 5000 + i} for i in items]}, open(d / "eval.json", "w"))
    assert merge(base, 2) == 4
    s = torch.load(f"{base}/samples.pt")
    assert s["x"].flatten().tolist() == [0, 1, 2, 3] and s["seeds"] == [5000, 5001, 5002, 5003]
    assert [o["seed"] for o in json.load(open(f"{base}/eval.json"))["objects"]] == [5000, 5001, 5002, 5003]


def test_kid_near_zero_for_same_distribution():
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=(200, 8)), rng.normal(size=(200, 8))
    same, shifted = kid_x1000(a, b), kid_x1000(a, b + 2.0)
    assert shifted > 0 and shifted > 20 * abs(same)  # the unbiased estimate is ~0 (either sign) for one distribution


def test_retrieval_scores():
    T = torch.eye(4)
    cs, r1, s = retrieval_scores(T.clone(), T)
    assert cs == 100.0 and r1 == 100.0 and s.shape == (4, 4)
    cs, r1, _ = retrieval_scores(T[[1, 0, 2, 3]], T)
    assert r1 == 50.0 and cs == 50.0


def test_clip_image_embed_averages_views():
    proj = torch.randn(3, 6)
    vm = lambda pixel_values: types.SimpleNamespace(image_embeds=pixel_values.mean((2, 3)) @ proj)
    e = clip_image_embed(vm, torch.rand(5, 4, 3, 32, 32), batch=7)
    assert e.shape == (5, 6) and torch.allclose(e.norm(dim=1), torch.ones(5), atol=1e-5)


def test_select_best_rule():
    rows = [{"i": 0, "realistic": True, "top1": True, "fg": 0.5, "heldout_lpips": 0.3},
            {"i": 1, "realistic": False, "top1": True, "fg": 0.5, "heldout_lpips": 0.1},
            {"i": 2, "realistic": True, "top1": False, "fg": 0.5, "heldout_lpips": 0.1},
            {"i": 3, "realistic": True, "top1": True, "fg": 0.01, "heldout_lpips": 0.1},
            {"i": 4, "realistic": True, "top1": True, "fg": 0.5, "heldout_lpips": 0.2}]
    ok, best = select_best(rows, 1)
    assert [r["i"] for r in ok] == [0, 4] and [r["i"] for r in best] == [4]
