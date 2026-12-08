"""
Unit tests for se3d/routes/r2_analysis.py: A1/A2/A6 summary (failure rule) and the A3 token
transport statistics on synthetic token latents. Loading runs and SE2 is not tested.

Run: python -m pytest se3d/tests/test_r2_analysis.py -q
"""
import math

import torch

from se3d.probes.p4_token_warp import G
from se3d.routes import r2_analysis as AN


def rec(lp, init_lp, ceil, init="z0", mu=0.0):
    return {"init": init, "mu": mu, "lpips": lp, "lpips_init": init_lp, "lpips_ceiling": ceil,
            "ang_zstar_zgt": 10.0, "ang_z0_zgt": 20.0, "ang_zstar_z0": 5.0,
            "lpips_redec_a10": 0.1, "lpips_redec_a20": 0.2, "lpips_redec_a40": 0.4}


def test_fidelity_summary_failure_rule():
    R = [rec(0.1, 0.3, 0.2),   # good: beats init and ceiling
         rec(0.4, 0.3, 0.5),   # fail: worse than its init
         rec(0.5, 0.6, 0.3),   # fail: > ceiling + 0.1
         rec(0.2, 0.3, 0.1, init="zgt")]
    a1 = AN.fidelity_summary(R)
    assert list(a1) == ["z0|mu0", "zgt|mu0"]
    assert a1["z0|mu0"]["n"] == 3 and a1["z0|mu0"]["failure_rate"] == 2 / 3
    assert a1["z0|mu0"]["frac_beats_ceiling"] == 2 / 3 and a1["zgt|mu0"]["failure_rate"] == 0.0


def test_transport_stats_perfect_transport():
    N = G * G
    z0 = torch.randn(N, 16)
    idx = torch.arange(N).roll(1)  # every target token comes from a different source token
    idx[:4] = -2  # disoccluded
    zt = z0[idx.clamp_min(0)]
    res = AN.transport_stats(zt, zt.clone(), z0, idx)
    assert res["zstar_recall1"] == 1.0 and res["zgt_recall1"] == 1.0
    assert abs(res["zstar_tok_cos_to_true_src"] - 1.0) < 1e-5
    assert abs(res["tok_cos_zstar_zgt_covis"] - 1.0) < 1e-5 and abs(res["tok_cos_zstar_zgt_disocc"] - 1.0) < 1e-5


def test_transport_stats_without_disoccluded_tokens_gives_nan():
    N = G * G
    z = torch.randn(N, 8)
    res = AN.transport_stats(z, z, z, torch.arange(N))
    assert math.isnan(res["zstar_cos_disocc"]) and math.isnan(res["tok_cos_zstar_zgt_disocc"])


def test_parser():
    a = AN.build_parser().parse_args(["--run", "r"])
    assert a.run == "r" and a.protocol == "dev_orbit"
