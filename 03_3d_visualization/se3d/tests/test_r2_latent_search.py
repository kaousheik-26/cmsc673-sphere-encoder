"""
Unit tests for se3d/routes/r2_latent_search.py: pair building from a render folder, the summary
table, the command line, and (GPU only) the search loop with a fake SE2 and a fake LPIPS.

Run: python -m pytest se3d/tests/test_r2_latent_search.py -q
"""
import json
import os

import pytest
import torch
import torch.nn.functional as F

from se3d.routes import r2_latent_search as LS


def test_build_pairs_matches_target_azimuths(tmp_path, monkeypatch):
    monkeypatch.setattr(LS, "DATA", str(tmp_path))
    os.makedirs(tmp_path / "proto" / "obj")
    frames = [{"azimuth": a} for a in (0.0, 15.0, 345.0, 90.0)]  # 345 deg = -15 deg
    json.dump({"frames": frames}, open(tmp_path / "proto" / "obj" / "cameras.json", "w"))
    assert LS.build_pairs("proto", ["obj"], [15, -15, 30]) == [("obj", 0, 1, 15), ("obj", 0, 2, -15)]


def test_summarize_results_groups_and_means():
    keys = ["lpips", "psnr", "lpips_init", "lpips_ceiling", "lpips_redec_a10", "lpips_redec_a20", "lpips_redec_a40",
            "ang_zstar_zgt", "ang_zstar_z0", "ang_z0_zgt", "ang_ED_zstar", "best_step"]
    rs = [{"init": "z0", "mu": 0.0, "delta": 15.0, **{k: v for k in keys}} for v in (1.0, 3.0)]
    rs.append({"init": "zgt", "mu": 1.0, "delta": 30.0, **{k: 5.0 for k in keys}})
    rows = LS.summarize_results(rs)
    assert list(rows) == ["z0|mu0|d15", "zgt|mu1|d30"]
    assert rows["z0|mu0|d15"]["lpips"] == 2.0 and rows["z0|mu0|d15"]["n"] == 2


def test_parser_defaults():
    a = LS.build_parser().parse_args(["--out", "o"])
    assert (a.steps, a.lr, a.optimizer, a.batch, a.mus) == (1500, 1e-2, "adam", 8, [0.0])
    assert a.inits == ["z0", "zgt", "warp", "random"]


class FakeSE2:
    radius = 4.0  # sqrt(T*C) for T=4, C=4

    def spherify(self, u):
        return F.normalize(u.flatten(1), dim=1).view_as(u) * self.radius

    def decode(self, z, y, a):  # latent [B,4,4] -> image [B,3,4,4] in [-1, 1]
        return torch.tanh(z)[:, None].expand(-1, 3, -1, -1)


@pytest.mark.gpu
def test_search_lowers_the_loss_and_keeps_the_best(monkeypatch):
    monkeypatch.setattr(LS, "_lpips_net", lambda net, dev: (lambda a, b: (a - b).abs().mean((1, 2, 3))))
    se2 = FakeSE2()
    z_t = se2.spherify(torch.randn(2, 4, 4, device="cuda"))
    x_t = se2.decode(z_t, None, 0) * 0.5 + 0.5
    u0 = torch.randn(2, 4, 4, device="cuda")
    best, log = LS.search(se2, x_t, u0, u0, z_t, None, steps=200, lr=5e-2, mu=0.0, a_dec=0.0)
    assert best["z"].shape == (2, 4, 4) and len(log) == 5
    assert all(a > b for a, b in zip(log[0]["lpips_vgg"], log[-1]["lpips_vgg"]))
    assert torch.all(best["lpips_alex"] <= torch.tensor(log[0]["lpips_alex"], device="cuda"))
