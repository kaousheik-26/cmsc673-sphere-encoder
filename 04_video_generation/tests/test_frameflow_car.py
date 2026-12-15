"""Unit tests for FrameFlow-CAR (spherevideo/frameflow_car.py) and its training loss / data / sampling code in
scripts/train_ak_car_flow.py. CPU only, tiny shapes (N=8 tokens x D=16 per frame, width 32, T=8 -> 2 chunks of C=4).

Groups:
  geometry + normalisation : ctx_index, tangent projection, unit-scale targets, to_sphere round trip, noise statistics,
                             context rotation angle, horizon scales s_k
  network                  : shapes, batch independence, spatial / temporal attention axes, CFG null context,
                             conditioning on tau / j / sigma_ctx, every context slot is used, CFG formula
  sampler                  : Heun / Euler with an x-prediction oracle land exactly on the target; rollout with an
                             oracle reproduces the clip and feeds the SAME context frames the trainer trains on;
                             fixed-seed eval noise does not depend on batch composition
  data                     : TrainSet reads context rows ctx_index(j) and chunk rows C*j+1..C*j+C, frames = chunk frames
  losses                   : every term is ~0 for a perfect prediction, positive and differentiable for a wrong one,
                             flow loss matches its formula, pixel loss is aligned frame by frame, gradients reach the
                             decoder, CFG dropout and context augmentation reach the network as intended
"""
import importlib.util
import math
import os.path as osp
import sys

import numpy as np
import pytest
import torch
import torch.nn as nn

REPO = osp.dirname(osp.dirname(osp.abspath(__file__)))  # <repo>/04_video_generation (holds spherevideo/, scripts/)
sys.path.insert(0, REPO)
sys.path.insert(0, osp.join(REPO, "scripts"))

from halfsphere.geometry import exp_map, f  # noqa: E402
from spherevideo.baselines import geo_deg  # noqa: E402
from spherevideo.frameflow import STBlock, rand_rotate  # noqa: E402
from spherevideo.frameflow_car import FrameFlowCAR, ctx_index  # noqa: E402
from spherevideo.predict import log_map  # noqa: E402

N, D, W, C, NCTX, T = 8, 16, 32, 4, 4, 8
L = N * D
STEP_DEG = 2.0


# ----------------------------------------------------------------------------------------------------------- helpers
def walk(n, step_deg=STEP_DEG, seed=0, B=None):
    """random walk on the sqrt(L) sphere: n frames [n,N,D] (or [B,n,N,D]), each step_deg from the previous one."""
    g = torch.Generator().manual_seed(seed)
    if B is not None:
        return torch.stack([walk(n, step_deg, seed * 1000 + b) for b in range(B)])
    z = [f(torch.randn(1, N, D, generator=g))]
    for _ in range(n - 1):
        z.append(rand_rotate(z[-1], torch.tensor([step_deg]), generator=g))
    return torch.cat(z)


def sk(T_=T, step=STEP_DEG):
    """horizon scales matching walk(): mean angle grows ~ step * sqrt(k) for a random walk; any positive vector works."""
    return torch.tensor([math.radians(step) * math.sqrt(k) for k in range(1, T_ + 1)])


def tiny(seed=0, randomize=True, **kw):
    torch.manual_seed(seed)
    net = FrameFlowCAR(sk(), C=C, n_ctx=NCTX, token_dim=D, n_tokens=N, width=W, depth=1, heads=2, **kw).eval()
    if randomize:  # adaLN-zero / zero-init embeddings make the net trivially insensitive at init: give them weights
        with torch.no_grad():
            for b in net.blocks:
                b.mod.weight.normal_(0, 0.05)
                b.mod.bias.normal_(0, 0.05)
            net.out_mod.weight.normal_(0, 0.05)
            net.jemb.weight.normal_(0, 0.5)
            net.null_c.normal_(0, 0.5)
    return net


def inputs(B=2, seed=0, j=1):
    Z = walk(T + 1, B=B, seed=seed)  # [B,T+1,N,D]
    ctx = Z[:, ctx_index(j, C, NCTX)]
    a = ctx[:, -1]
    tgt = Z[:, C * j + 1:C * j + C + 1]
    g = torch.Generator().manual_seed(seed + 7)
    x = torch.randn(B, C, N, D, generator=g)
    return Z, ctx, a, tgt, x


def tangent_dot(a, v):  # per frame <a, v> / (|a||v|)
    a = a[:, None].expand_as(v).flatten(2)
    v = v.flatten(2)
    return ((a * v).sum(-1) / (a.norm(dim=-1) * v.norm(dim=-1).clamp_min(1e-12))).abs()


# ------------------------------------------------------------------------------------------------ trainer import
@pytest.fixture(scope="module")
def tr(tmp_path_factory):
    """import scripts/train_ak_car_flow.py as a module (it parses argv at import) with tiny settings."""
    out = str(tmp_path_factory.mktemp("car_out"))
    old = sys.argv
    sys.argv = ["train_ak_car_flow.py", "--out", out, "--C", str(C), "--n_ctx", str(NCTX)]
    try:
        spec = importlib.util.spec_from_file_location("train_ak_car_flow_ut", osp.join(REPO, "scripts", "train_ak_car_flow.py"))
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
    finally:
        sys.argv = old
    m.args.T = T
    return m


@pytest.fixture
def targs(tr):
    """per-test copy of the trainer args (restored afterwards)."""
    saved = dict(vars(tr.args))
    tr.args.T, tr.args.C, tr.args.n_ctx = T, C, NCTX
    tr.args.ctx_aug_max, tr.args.cond_drop, tr.args.pix_frames = 0.0, 0.0, 0
    tr.args.lpips_cl = 0
    yield tr.args
    vars(tr.args).clear()
    vars(tr.args).update(saved)


class StubBB:
    """decoder stand-in: fixed linear map latent -> 3x8x8 image in [-1,1] (trainable, so gradient flow can be checked)."""

    def __init__(self, seed=0):
        torch.manual_seed(seed)
        self.g = nn.Module()
        self.g.decoder = nn.Linear(L, 3 * 8 * 8)

    def decode(self, z, _t):
        return torch.tanh(self.g.decoder(z.flatten(1).float() / math.sqrt(L) * 4)).view(-1, 3, 8, 8)


class StubLP:
    """LPIPS stand-in: mean |x - y| per image, shape [n,1,1,1] like lpips."""

    @staticmethod
    def fn(x, y):
        return (x - y).abs().mean(dim=(1, 2, 3)).view(-1, 1, 1, 1)


class OracleNet(FrameFlowCAR):
    """x-prediction oracle for sigma = 0 (x0 = 0 -> x_tau = tau y): returns x_tau / tau + delta. Records its inputs."""

    def __init__(self, delta=None):
        super().__init__(sk(), C=C, n_ctx=NCTX, token_dim=D, n_tokens=N, width=W, depth=1, heads=2)
        self.delta, self.calls = delta, []

    def forward(self, ctx, x, tau, j, sig, drop=None):
        self.calls.append(dict(ctx=ctx.detach().clone(), x=x.detach().clone(), tau=tau.detach().clone(), j=j.clone(),
                               sig=sig.detach().clone(), drop=None if drop is None else drop.clone()))
        y = x.float() / tau.float().view(-1, 1, 1, 1).clamp_min(1e-6)
        return y if self.delta is None else y + self.delta


def joint_batch(B=3, seed=0, j=(1, 0, 1), step_deg=STEP_DEG):
    Zs = torch.stack([walk(T + 1, step_deg, seed * 1000 + b) for b in range(B)])
    jj = torch.tensor(list(j)[:B])
    ctx = torch.stack([Zs[b, ctx_index(int(jj[b]), C, NCTX)] for b in range(B)])
    tgt = torch.stack([Zs[b, C * int(jj[b]) + 1:C * int(jj[b]) + C + 1] for b in range(B)])
    return ctx, tgt, jj


def frames_of(bb, tgt):
    with torch.no_grad():
        x = bb.decode(tgt.reshape(-1, N, D), 0.0)
    return ((x + 1) * 127.5).round().clamp(0, 255).to(torch.uint8).view(*tgt.shape[:2], 3, 8, 8)


def run_joint(tr, net, ctx, tgt, fr, j, bb=None):
    bb = bb or StubBB()
    jm = tr.Joint(net, bb, StubLP())
    tot, parts = jm(ctx, tgt, fr, j)
    return tot, dict(zip(tr.PARTS, parts.tolist())), bb


# ================================================================================================ geometry / norms
def test_ctx_index_layout():
    assert ctx_index(0, 4, 4) == [0, 0, 0, 0, 0]
    assert ctx_index(1, 4, 4) == [0, 1, 2, 3, 4]
    assert ctx_index(3, 4, 4) == [0, 9, 10, 11, 12]
    for j in range(8):
        ci = ctx_index(j, 4, 4)
        assert ci[0] == 0 and ci[-1] == 4 * j  # z0 first, anchor = frame right before the chunk
        assert max(ci) < 4 * j + 1  # no context frame from the chunk or the future
        assert ci[1:] == sorted(ci[1:])


def test_tan_projects_onto_tangent_plane():
    net = tiny()
    _, _, a, _, x = inputs()
    v = net.tan(a, x * 5 + a[:, None])  # includes a radial component that must be removed
    assert float(tangent_dot(a, v).max()) < 1e-5


def test_unit_scale_target_and_to_sphere_roundtrip():
    """y = log_a(z)/s_c must invert exactly through to_sphere, land on the sqrt(L) sphere, and be ~unit RMS."""
    net = tiny()
    Z, ctx, a, tgt, _ = inputs(B=4)
    B = a.shape[0]
    ar = a[:, None].expand(B, C, N, D).reshape(B * C, N, D)
    y = log_map(ar, tgt.reshape(B * C, N, D)).view(B, C, N, D) / net.s_c.view(1, C, 1, 1)
    back = net.to_sphere(a, y)
    assert float(geo_deg(back.reshape(-1, N, D), tgt.reshape(-1, N, D)).max()) < 0.05
    assert torch.allclose(back.flatten(2).norm(dim=-1), torch.full((B, C), math.sqrt(L)), rtol=1e-4)
    rms = y.square().mean(dim=(2, 3)).sqrt()  # per frame
    assert 0.3 < float(rms.mean()) < 3.0, f"targets not unit scale: rms {rms.mean():.3f}"


def test_noise_statistics_vinayak_rho():
    """x0_i = rho e + sqrt(1-rho^2) e_i: per-element variance ~sigma^2, correlation between frames ~rho^2, tangent."""
    net = tiny()
    torch.manual_seed(0)
    a = f(torch.randn(64, N, D))
    for rho in (0.0, 0.7, 0.9):
        x0 = net.noise(a, rho, sigma=1.0)
        assert float(tangent_dot(a, x0).max()) < 1e-5
        v = x0.flatten(2)
        assert abs(float(v.var()) - 1.0) < 0.08
        u = v / v.norm(dim=-1, keepdim=True)
        corr = float((u[:, 0] * u[:, 1]).sum(-1).mean())
        assert abs(corr - rho ** 2) < 0.05, (rho, corr)
    shared = torch.randn(64, 1, N, D)
    x1, x2 = net.noise(a, 0.7, shared=shared), net.noise(a, 0.7, shared=shared)
    u1, u2 = x1.flatten(2), x2.flatten(2)
    c12 = float(((u1 / u1.norm(dim=-1, keepdim=True)) * (u2 / u2.norm(dim=-1, keepdim=True))).sum(-1).mean())
    assert abs(c12 - 0.49) < 0.05  # passing `shared` correlates noise ACROSS chunks (--rho_clip 1)


def test_rand_rotate_angle_is_sigma():
    z = f(torch.randn(16, N, D))
    sig = torch.linspace(0.0, 8.0, 16)
    r = rand_rotate(z, sig)
    assert torch.allclose(geo_deg(z, r), sig, atol=0.02)
    assert torch.allclose(r.flatten(1).norm(dim=-1), torch.full((16,), math.sqrt(L)), rtol=1e-4)


def test_horizon_scale_is_mean_angle_from_frame0(tr, targs, monkeypatch):
    Zs = walk(T + 1, seed=3)

    class FakeLat:
        def rows(self, shard, idx):
            return Zs[np.asarray(idx)].half()

    monkeypatch.setattr(tr, "Lat", FakeLat)
    targs.sk_windows = 4
    s = tr.horizon_scale([{"shard": "x", "start": 0, "valid": [0]}], 0, 1, torch.device("cpu"))
    want = torch.deg2rad(geo_deg(Zs[:1].expand(T, N, D).half().float(), Zs[1:].half().float()))
    assert s.shape == (T,) and torch.allclose(s, want, rtol=1e-3, atol=1e-5)


# ======================================================================================================== network
def test_forward_shape_dtype():
    net = tiny()
    _, ctx, _, _, x = inputs(B=2)
    y = net(ctx, x, torch.rand(2), torch.tensor([1, 0]), torch.zeros(2))
    assert y.shape == (2, C, N, D) and y.dtype == torch.float32 and torch.isfinite(y).all()


def test_batch_rows_independent():
    net = tiny()
    _, ctx, _, _, x = inputs(B=2)
    args = (torch.tensor([0.3, 0.6]), torch.tensor([1, 1]), torch.zeros(2))
    y = net(ctx, x, *args)
    x2, c2 = x.clone(), ctx.clone()
    x2[1] += torch.randn_like(x2[1])
    c2[1] = f(torch.randn(1 + NCTX, N, D))
    y2 = net(c2, x2, *args)
    assert torch.allclose(y[0], y2[0], atol=1e-5) and not torch.allclose(y[1], y2[1], atol=1e-3)


@pytest.mark.parametrize("axis", ["s", "t"])
def test_stblock_attention_axis(axis):
    """'s' mixes tokens within a frame only; 't' mixes frames at one token position only."""
    torch.manual_seed(0)
    blk = STBlock(W, 2, axis)
    with torch.no_grad():
        blk.mod.weight.normal_(0, 0.1)
        blk.mod.bias.normal_(0, 0.1)
    F_, P = 5, 6
    h = torch.randn(1, F_, P, W)
    c = torch.randn(1, W)
    h2 = h.clone()
    h2[0, 2, 3] += torch.randn(W)  # perturb frame 2, token 3 (random: a constant shift is removed by LayerNorm)
    d = (blk(h2, c) - blk(h, c)).abs().sum(-1)[0]  # [F,P]
    changed = d > 1e-5
    if axis == "s":
        assert changed[2].any() and changed[2].sum() > 1 and not changed[[0, 1, 3, 4]].any()
    else:
        assert changed[:, 3].sum() > 1 and not changed[:, [0, 1, 2, 4, 5]].any()


def test_cfg_null_context_ignores_context():
    net = tiny()
    _, ctx, _, _, x = inputs(B=1)
    tau, j, s = torch.tensor([0.4]), torch.tensor([1]), torch.zeros(1)
    drop = torch.tensor([True])
    y1 = net(ctx, x, tau, j, s, drop)
    y2 = net(f(torch.randn_like(ctx)), x, tau, j, s, drop)
    assert torch.allclose(y1, y2, atol=1e-5)
    y3 = net(ctx, x, tau, j, s, ~drop)
    assert not torch.allclose(y1, y3, atol=1e-3)


@pytest.mark.parametrize("which", ["tau", "j", "sig", "x"])
def test_conditioning_inputs_change_output(which):
    net = tiny()
    _, ctx, _, _, x = inputs(B=1)
    kw = dict(tau=torch.tensor([0.4]), j=torch.tensor([1]), sig=torch.tensor([0.0]))
    y = net(ctx, x, kw["tau"], kw["j"], kw["sig"])
    kw2 = dict(kw)
    x2 = x
    if which == "tau":
        kw2["tau"] = torch.tensor([0.8])
    elif which == "j":
        kw2["j"] = torch.tensor([5])
    elif which == "sig":
        kw2["sig"] = torch.tensor([3.0])
    else:
        x2 = x + 0.5 * torch.randn_like(x)
    y2 = net(ctx, x2, kw2["tau"], kw2["j"], kw2["sig"])
    assert (y - y2).abs().max() > 1e-3


def test_every_context_slot_reaches_the_output():
    net = tiny()
    net.blocks = nn.ModuleList([b for b in net.blocks])
    _, ctx, _, _, x = inputs(B=1, j=2)
    ctx = ctx.clone().requires_grad_(True)
    y = net(ctx, x, torch.tensor([0.5]), torch.tensor([2]), torch.zeros(1))
    y.square().sum().backward()
    g = ctx.grad.flatten(2).norm(dim=-1)[0]  # [1+n_ctx]
    assert (g > 1e-8).all(), g


def test_xpred_cfg_formula():
    net = tiny()
    _, ctx, a, _, x = inputs(B=1)
    j, s = torch.tensor([1]), torch.zeros(1)
    xt = net.tan(a, x)
    yc = net.xpred(ctx, a, xt, j, s, 0.3, guidance=1.0)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        yu = net(ctx, xt, torch.tensor([0.3]), j, s, torch.tensor([True])).float()
    yu = net.tan(a, yu)
    yg = net.xpred(ctx, a, xt, j, s, 0.3, guidance=2.5)
    assert torch.allclose(yg, yu + 2.5 * (yc - yu), atol=2e-2 * float(yc.abs().max()))


def test_head_init_normal_gives_nonzero_and_zero_gives_zero():
    _, ctx, _, _, x = inputs(B=1)
    a = (torch.tensor([0.5]), torch.tensor([1]), torch.zeros(1))
    assert tiny(randomize=False, head_init="zero")(ctx, x, *a).abs().max() == 0
    assert tiny(randomize=False)(ctx, x, *a).abs().max() > 0


# ======================================================================================================== sampler
class ChunkOracle(FrameFlowCAR):
    """returns the true unit-scale tangent of the clip's chunk j relative to the CURRENT anchor (ctx[:, -1]); records ctx."""

    def __init__(self, Z):
        super().__init__(sk(), C=C, n_ctx=NCTX, token_dim=D, n_tokens=N, width=W, depth=1, heads=2)
        self.Z, self.seen = Z, []  # Z [B,T+1,N,D]

    def forward(self, ctx, x, tau, j, sig, drop=None):
        B0 = self.Z.shape[0]
        reps = x.shape[0] // B0  # CFG doubles the batch
        jj = int(j[0])
        a = ctx[:B0, -1].float()
        tgt = self.Z[:, C * jj + 1:C * jj + C + 1].float()
        ar = a[:, None].expand(B0, C, N, D).reshape(B0 * C, N, D)
        y = log_map(ar, tgt.reshape(B0 * C, N, D)).view(B0, C, N, D) / self.s_c.view(1, C, 1, 1)
        self.seen.append((jj, ctx[:B0].detach().clone()))
        return y.repeat(reps, 1, 1, 1)


@pytest.mark.parametrize("method,guidance", [("heun", 1.0), ("heun", 1.5), ("euler", 1.0)])
def test_sample_chunk_with_oracle_hits_target(method, guidance):
    Z = walk(T + 1, B=2, seed=5)
    net = ChunkOracle(Z)
    j = 1
    ctx = Z[:, ctx_index(j, C, NCTX)]
    x0 = net.noise(ctx[:, -1], 0.7)
    zc, _ = net.sample_chunk(ctx, torch.full((2,), j), x0, steps=6, guidance=guidance, method=method)
    err = geo_deg(zc.reshape(-1, N, D), Z[:, C * j + 1:C * j + C + 1].reshape(-1, N, D))
    assert float(err.max()) < 0.05, err


def test_rollout_reproduces_clip_and_uses_training_context():
    Z = walk(T + 1, B=2, seed=6)
    net = ChunkOracle(Z)
    nf = lambda j, a: net.noise(a, 0.7)
    out = net.rollout(Z[:, 0], T, nf, steps=4, guidance=1.0)
    assert out.shape == (2, T, N, D)
    assert float(geo_deg(out.reshape(-1, N, D), Z[:, 1:].reshape(-1, N, D)).max()) < 0.1
    first_call = {}
    for jj, ctx in net.seen:
        first_call.setdefault(jj, ctx)
    assert sorted(first_call) == list(range(T // C))
    for jj, ctx in first_call.items():  # the context the sampler builds == the context TrainSet reads for chunk jj
        want = Z[:, ctx_index(jj, C, NCTX)]
        assert float(geo_deg(ctx.reshape(-1, N, D), want.reshape(-1, N, D)).max()) < 0.1, jj


def test_eval_noise_independent_of_batch_composition(tr, targs):
    torch.manual_seed(0)
    net = tiny()
    targs.rho, targs.sigma, targs.rho_clip, targs.eval_seed, targs.ctx_sig_eval = 0.7, 1.0, 1, 0, 0.0
    targs.sample_steps, targs.guidance = 3, 1.0
    Z = walk(T + 1, B=2, seed=8)
    both = tr.car_rollout(net, Z[:, 0], [3, 5], 0, torch.device("cpu"))
    one = tr.car_rollout(net, Z[1:, 0], [5], 0, torch.device("cpu"))
    assert torch.allclose(both[1], one[0], atol=1e-3)
    other = tr.car_rollout(net, Z[1:, 0], [5], 1, torch.device("cpu"))
    assert not torch.allclose(other[0], one[0], atol=1e-3)  # repeat index changes the noise


# =========================================================================================================== data
def test_trainset_reads_context_and_chunk_rows(tr, targs, monkeypatch):
    rows_seen, frames_seen = [], []

    class FakeLat:
        def rows(self, shard, idx):
            idx = np.asarray(idx)
            rows_seen.append(idx.copy())
            return torch.from_numpy(idx.astype(np.float16))[:, None, None].expand(len(idx), N, D)

    def fake_frames(vid, f0, idx):
        frames_seen.append((f0, np.asarray(idx).copy()))
        return torch.zeros(len(idx), 3, 8, 8, dtype=torch.uint8)

    monkeypatch.setattr(tr, "Lat", FakeLat)
    monkeypatch.setattr(tr, "load_frames", fake_frames)
    start = 1000
    ds = tr.TrainSet([{"video_id": "v", "shard": "s", "start": start, "valid": [0, 5, 9]}])
    for seed in range(40):
        ctx, chunk, fr, j = ds[(0, seed)]
        j = int(j)
        f0, idx = frames_seen[-1]
        assert ctx.shape == (1 + NCTX, N, D) and chunk.shape == (C, N, D) and fr.shape[0] == C
        got_ctx = ctx[:, 0, 0].float().numpy().astype(int) - start - f0
        got_chunk = chunk[:, 0, 0].float().numpy().astype(int) - start - f0
        assert list(got_ctx) == ctx_index(j, C, NCTX)
        assert list(got_chunk) == [C * j + 1 + q for q in range(C)]
        assert list(idx) == list(got_chunk)  # pixel frames are exactly the chunk frames
        assert 0 <= j < T // C


# ========================================================================================================= losses
def test_losses_vanish_for_perfect_prediction(tr, targs):
    targs.sigma, targs.rho = 0.0, 0.7
    ctx, tgt, j = joint_batch()
    bb = StubBB()
    fr = frames_of(bb, tgt)
    tot, P, _ = run_joint(tr, OracleNet(), ctx, tgt, fr, j, bb)
    for k in ("flow", "lat", "mot", "pair", "prof", "cos"):
        assert abs(P[k]) < 1e-3, (k, P[k])
    assert P["dir"] < 1e-3
    assert P["l1"] < 5e-3 and P["lpips"] < 5e-3  # uint8 quantisation of the target frames only
    assert abs(P["move_ratio"] - 1) < 1e-2


def test_flow_loss_matches_formula(tr, targs):
    """l_flow = mean_{b,i} ||P_a(delta)||^2_mean / (1 - tau_b)^2 for an x-prediction off by delta."""
    targs.sigma, targs.rho = 0.0, 0.7
    ctx, tgt, j = joint_batch()
    torch.manual_seed(1)
    delta = 0.1 * torch.randn(3, C, N, D)
    net = OracleNet(delta)
    torch.manual_seed(2)
    _, P, _ = run_joint(tr, net, ctx, tgt, frames_of(StubBB(), tgt), j)
    tau = net.calls[0]["tau"]
    a = ctx[:, -1]
    xerr = net.tan(a, delta).square().mean(dim=(2, 3))
    want = (xerr / (1 - tau).clamp_min(targs.clamp).square()[:, None]).mean()
    assert abs(P["flow"] - float(want)) < 1e-4 * max(1.0, float(want))


@pytest.mark.parametrize("term", ["flow", "lat", "mot", "pair", "prof", "cos", "dir", "l1", "lpips"])
def test_each_loss_positive_and_differentiable(tr, targs, term):
    targs.sigma, targs.rho = 0.0, 0.7
    targs.aux_tau = 0  # unit chunk weights so every aux term is active regardless of tau
    for w in ("w_flow", "w_pix", "w_lat", "w_mot", "w_shape", "w_dir"):
        setattr(targs, w, 0.0)
    weight = {"flow": "w_flow", "lat": "w_lat", "mot": "w_mot", "dir": "w_dir", "l1": "w_pix", "lpips": "w_pix",
              "pair": "w_shape", "prof": "w_shape", "cos": "w_shape"}[term]
    setattr(targs, weight, 1.0)
    if term in ("pair", "prof", "cos"):
        tr.SP[:] = [1.0 if t == term else 0.0 for t in ("pair", "prof", "cos")]
    ctx, tgt, j = joint_batch()
    torch.manual_seed(3)
    delta = (0.3 * torch.randn(3, C, N, D)).requires_grad_(True)
    try:
        tot, P, _ = run_joint(tr, OracleNet(delta), ctx, tgt, frames_of(StubBB(), tgt), j)
        assert P[term] > 1e-4, (term, P[term])
        tot.backward()
        assert delta.grad is not None and float(delta.grad.abs().sum()) > 0, term
    finally:
        tr.SP[:] = [float(x) for x in targs.shape_parts.split(",")]


def test_pixel_loss_is_aligned_with_chunk_frames(tr, targs):
    """frames shuffled within the chunk must raise the pixel loss (catches an off-by-one between latents and frames)."""
    targs.sigma, targs.rho = 0.0, 0.7
    ctx, tgt, j = joint_batch(step_deg=30.0)  # frames far apart so a one-frame shift is visible in pixels
    bb = StubBB()
    fr = frames_of(bb, tgt)
    _, ok, _ = run_joint(tr, OracleNet(), ctx, tgt, fr, j, bb)
    _, bad, _ = run_joint(tr, OracleNet(), ctx, tgt, fr.roll(1, dims=1), j, bb)
    assert bad["l1"] > 5 * max(ok["l1"], 1e-3)


def test_pixel_loss_trains_the_decoder(tr, targs):
    targs.sigma, targs.rho = 0.0, 0.7
    ctx, tgt, j = joint_batch()
    bb = StubBB()
    fr = frames_of(StubBB(seed=1), tgt)  # different "real" frames -> nonzero pixel loss
    tot, P, bb = run_joint(tr, OracleNet(), ctx, tgt, fr, j, bb)
    tot.backward()
    assert P["l1"] > 1e-3 and float(bb.g.decoder.weight.grad.abs().sum()) > 0


def test_cfg_dropout_reaches_the_network(tr, targs):
    targs.sigma, targs.rho = 0.0, 0.7
    ctx, tgt, j = joint_batch()
    for p, want in ((1.0, True), (0.0, False)):
        targs.cond_drop = p
        net = OracleNet()
        run_joint(tr, net, ctx, tgt, frames_of(StubBB(), tgt), j)
        assert bool(net.calls[0]["drop"].all()) is want and bool(net.calls[0]["drop"].any()) is want


def test_context_augmentation_spares_z0_and_chunk0_and_reports_sigma(tr, targs):
    targs.sigma, targs.rho = 0.0, 0.7
    targs.ctx_aug_max, targs.ctx_aug_p = 6.0, 1.0
    ctx, tgt, j = joint_batch(B=3, j=(1, 0, 1))
    net = OracleNet()
    torch.manual_seed(4)
    _, P, _ = run_joint(tr, net, ctx, tgt, frames_of(StubBB(), tgt), j)
    seen, sig = net.calls[0]["ctx"].float(), net.calls[0]["sig"]
    assert torch.equal(seen[:, 0], ctx[:, 0].float())  # z0 never augmented
    assert float(sig[1]) == 0.0 and float(geo_deg(seen[1], ctx[1].float()).max()) < 0.01  # chunk 0 untouched (0 deg)
    for b in (0, 2):
        ang = geo_deg(seen[b, 1:], ctx[b, 1:].float())
        assert 0 < float(sig[b]) <= 6.0
        assert torch.allclose(ang, torch.full_like(ang, float(sig[b])), atol=0.05), (ang, sig[b])
    # the target is defined from the (augmented) anchor, so a perfect prediction still has ~zero flow loss
    assert abs(P["flow"]) < 1e-3


def test_tau_is_shared_within_chunk_and_in_unit_interval(tr, targs):
    targs.sigma, targs.rho = 0.0, 0.7
    torch.manual_seed(0)
    t = tr.sample_tau(10000, torch.device("cpu"))
    assert t.shape == (10000,) and float(t.min()) >= 0 and float(t.max()) <= 1
    ctx, tgt, j = joint_batch()
    net = OracleNet()
    run_joint(tr, net, ctx, tgt, frames_of(StubBB(), tgt), j)
    assert net.calls[0]["tau"].shape == (3,)  # one tau per chunk, broadcast over its C frames


# ======================================================================================= cross-chunk noise / manifold
# 2026-12-03: two suspected train/sample gaps were measured on the step-7.5K checkpoint (10 val clips, diag_ar.py):
#   per-chunk shared noise (= training) instead of per-clip: rollout LPIPS 0.482 vs 0.433 (worse) -> --rho_clip 1 is kept
#   re-projecting generated frames onto the per-token sphere: 0.433 vs 0.433 (no effect) -> token drift is harmless
# The tests below pin the intended behaviour instead of flagging them as bugs.
def test_rho_clip_controls_cross_chunk_noise_correlation(tr, targs):
    targs.rho, targs.sigma, targs.eval_seed, targs.sample_steps, targs.guidance = 0.7, 1.0, 0, 1, 1.0
    for clip, want in ((1, 0.49), (0, 0.0)):
        targs.rho_clip = clip
        net = tiny()
        seen = []
        orig = net.rollout

        def spy(z0_, T_, nf, sig=0.0, **kw):
            a = z0_.float()
            seen.extend([nf(0, a), nf(1, a)])
            return orig(z0_, C, nf, sig=sig, steps=1, guidance=1.0)
        net.rollout = spy
        tr.car_rollout(net, f(torch.randn(64, N, D)), list(range(64)), 0, torch.device("cpu"))
        u0, u1 = [s_.flatten(2) / s_.flatten(2).norm(dim=-1, keepdim=True) for s_ in seen]
        assert abs(float((u0 * u1).sum(-1).mean()) - want) < 0.05, clip


def test_generated_frames_token_drift_is_small():
    """latents are unit-RMS per token; whole-frame exp_map lets tokens drift slightly (measured harmless at < 1%)."""
    from halfsphere.geometry import f_local
    net = tiny()
    g = torch.Generator().manual_seed(0)
    z0 = f_local(torch.randn(2, N, D, generator=g))
    out = net.rollout(z0, T, lambda j, a: net.noise(a, 0.7), steps=3, guidance=1.0)
    assert torch.allclose(out.flatten(2).norm(dim=-1), torch.full(out.shape[:2], math.sqrt(L)), rtol=1e-4)  # frame sphere exact
    assert float((out.square().mean(-1).sqrt() - 1).abs().max()) < 0.02
