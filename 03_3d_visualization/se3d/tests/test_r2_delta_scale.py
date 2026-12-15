"""
Unit tests for se3d/routes/r2_delta_scale.py: loading and merging search parts, the latent move
loss, the object split and the command line. Training needs a GPU and SE2 and is not tested.

Run: python -m pytest se3d/tests/test_r2_delta_scale.py -q
"""
import torch

from se3d.routes import r2_delta_scale as DS


def write_part(path, objs, views, fill):
    O, V = len(objs), len(views)
    torch.save({"objs": objs, "tgt_views": views, "z0": torch.full((O, 2, 3), fill),
                "zstar": torch.full((O, V, 2, 3), fill), "zgt": torch.full((O, V, 2, 3), fill + 1),
                "w2c": torch.eye(4).expand(O, 1 + V, 4, 4).clone(), "K": torch.eye(3).expand(O, 1 + V, 3, 3).clone(),
                "lpips_zstar": torch.zeros(O, V), "lpips_ceiling": torch.ones(O, V)}, path)


def test_load_parts_concatenates_in_numeric_part_order(tmp_path):
    write_part(tmp_path / "part10.pt", ["c"], [1, 3], 2.0)
    write_part(tmp_path / "part2.pt", ["a", "b"], [1, 3], 1.0)
    c = DS.load_parts(str(tmp_path))
    assert c["objs"] == ["a", "b", "c"] and c["tgt_views"] == [1, 3]
    assert c["z0"].shape == (3, 2, 3) and c["z0"][2, 0, 0] == 2.0


def test_load_many_appends_camera_steps(tmp_path):
    (tmp_path / "r1").mkdir()
    (tmp_path / "r2").mkdir()
    write_part(tmp_path / "r1" / "part0.pt", ["a", "b"], [1, 3], 1.0)
    write_part(tmp_path / "r2" / "part0.pt", ["a", "b"], [6], 5.0)
    c = DS.load_many([str(tmp_path / "r1"), str(tmp_path / "r2")])
    assert c["tgt_views"] == [1, 3, 6] and c["zstar"].shape == (2, 3, 2, 3)
    assert c["w2c"].shape == (2, 4, 4, 4) and c["zstar"][0, 2, 0, 0] == 5.0


def test_latent_move_loss_zero_for_equal_and_positive_otherwise():
    y = torch.randn(4, 5, 6)
    assert DS.latent_move_loss(y, y).abs() < 1e-6
    assert DS.latent_move_loss(-y, y) > 2.0


def test_split_indices():
    tr, te, ev = DS.split_indices(10, 3, max_train=4, n_eval=2)
    assert tr == [0, 1, 2, 3] and te == [7, 8, 9] and ev == [7, 8]
    assert DS.split_indices(10, 3)[0] == list(range(7))


def test_parser_defaults():
    a = DS.build_parser().parse_args(["--out", "o"])
    assert (a.arch, a.width, a.depth, a.heads, a.steps, a.batch, a.n_test, a.n_eval) == ("mixer", 512, 8, 8, 60000, 8, 1000, 200)
