"""FrameFlow: clip-level stochastic image-to-video in the SE2 latent space.

Given the SE2 latent z0 of the first frame, generate the next T frames jointly by rectified flow matching in the
tangent space at z0 (every frame is mapped back onto SE2's sphere with exp_map, so the SE2 decoder renders it).

  target   y_k = log_map(z0, z_k) / s_k          k = 1..T   (s_k = typical angle at horizon k, so y ~ unit RMS)
  path     x_tau = (1 - tau) x_0 + tau y          x_0 = per-frame Gaussian noise projected to the tangent at z0
  loss     || v(x_tau, tau | z0~, sigma) - (y - x_0) ||^2  over valid frames
  sample   Euler from tau = 0 -> 1, then z_k = exp_map(z0, s_k y_k)

z0~ is the conditioning frame after SVD-style noise augmentation (a random tangent rotation of sigma degrees); the
angle sigma is a conditioning input, so at test time it is a knob (0 = clean). With probability cond_drop the frame
is dropped (null conditioning) to allow classifier-free guidance.

Network: patchify the 16x16 token grid into (16/p)^2 patches, then alternate spatial attention (within a frame) and
temporal attention (across the T frames of one patch), adaLN-conditioned on (tau, sigma).

mode='framenet' (opt-in; default 'flow'): the same network used as a one-shot deterministic regressor, i.e. the
tau = 1 / no-noise limit: input clip x = 0, tau = 1, sigma = 0, no condition dropout / aug;
loss ||y^ - y||^2 (+ cons_w x the same consistency term with e = s_k (y^ - y) / mean(s)); sample = one pass + exp map.

`generator` may be one torch.Generator (default) or a list of B generators, one per batch row, so that a row's noise
does not depend on batch size / composition (used for per-window eval seeds).
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from halfsphere.geometry import exp_map, tangent, bnorm, _bv
from spherevideo.framenet import time_embedding
from spherevideo.predict import log_map


def _randn(shape, device, generator=None):
    """torch.randn(shape); a list/tuple `generator` draws row b of the leading dim from generator[b]."""
    if isinstance(generator, (list, tuple)):
        assert len(generator) == shape[0], (len(generator), shape)
        return torch.stack([torch.randn(tuple(shape[1:]), device=device, generator=g) for g in generator])
    return torch.randn(shape, device=device, generator=generator)


def rand_rotate(z, sigma_deg, generator=None):
    """Rotate each sample by sigma degrees along a random tangent direction (z on the sqrt(L) sphere)."""
    L = z[0].numel()
    u = tangent(z, _randn(z.shape, z.device, generator))
    u = u * _bv(math.sqrt(L) / bnorm(u).clamp_min(1e-12), u)
    return exp_map(z, u * _bv(torch.deg2rad(sigma_deg.float()), u))


class Attn(nn.Module):
    def __init__(self, dim, heads, qk_norm=True):
        super().__init__()
        self.h = heads
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.qn = nn.RMSNorm(dim // heads) if qk_norm else nn.Identity()
        self.kn = nn.RMSNorm(dim // heads) if qk_norm else nn.Identity()

    def forward(self, x):
        B, N, C = x.shape
        q, k, v = self.qkv(x).view(B, N, 3, self.h, C // self.h).permute(2, 0, 3, 1, 4)
        o = F.scaled_dot_product_attention(self.qn(q), self.kn(k), v)
        return self.proj(o.transpose(1, 2).reshape(B, N, C))


class STBlock(nn.Module):
    """adaLN block attending over `axis` ('s' = within a frame, 't' = across frames)."""

    def __init__(self, dim, heads, axis, mlp_ratio=4.0, dropout=0.0):
        super().__init__()
        self.axis = axis
        self.n1 = nn.LayerNorm(dim, elementwise_affine=False)
        self.attn = Attn(dim, heads)
        self.n2 = nn.LayerNorm(dim, elementwise_affine=False)
        self.mlp = nn.Sequential(nn.Linear(dim, int(dim * mlp_ratio)), nn.GELU(approximate="tanh"), nn.Dropout(dropout),
                                 nn.Linear(int(dim * mlp_ratio), dim))
        self.mod = nn.Linear(dim, 6 * dim)
        nn.init.zeros_(self.mod.weight)
        nn.init.zeros_(self.mod.bias)

    def forward(self, h, c):  # h [B, T, P, C], c [B, C]
        B, T, P, C = h.shape
        s1, b1, g1, s2, b2, g2 = self.mod(c)[:, None, None].chunk(6, dim=-1)
        x = self.n1(h) * (1 + s1) + b1
        if self.axis == "s":
            a = self.attn(x.reshape(B * T, P, C)).view(B, T, P, C)
        else:
            a = self.attn(x.transpose(1, 2).reshape(B * P, T, C)).view(B, P, T, C).transpose(1, 2)
        h = h + g1 * a
        x = self.n2(h) * (1 + s2) + b2
        return h + g2 * self.mlp(x)


class ClipFlowNet(nn.Module):
    def __init__(self, token_dim=384, grid=16, frames=32, patch=2, width=512, depth=8, heads=8, dropout=0.0, grad_ckpt=False):
        super().__init__()
        self.D, self.G, self.T, self.p = token_dim, grid, frames, patch
        self.grad_ckpt = grad_ckpt  # activation checkpointing per STBlock (training with grad only)
        pd = token_dim * patch * patch
        self.P = (grid // patch) ** 2
        self.inp_x = nn.Linear(pd, width)
        self.inp_z = nn.Linear(pd, width)
        self.null_z = nn.Parameter(torch.zeros(1, 1, self.P, width))
        self.pos_s = nn.Parameter(torch.randn(1, 1, self.P, width) * 0.02)
        self.pos_t = nn.Parameter(torch.randn(1, frames, 1, width) * 0.02)
        self.cond = nn.Sequential(nn.Linear(2 * width, width), nn.SiLU(), nn.Linear(width, width))
        self.blocks = nn.ModuleList([STBlock(width, heads, "st"[i % 2], dropout=dropout) for i in range(2 * depth)])
        self.out_norm = nn.LayerNorm(width, elementwise_affine=False)
        self.out_mod = nn.Linear(width, 2 * width)
        self.out = nn.Linear(width, pd)
        for m in (self.out, self.out_mod):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)

    def patchify(self, z):  # [..., N, D] -> [..., P, p*p*D]
        lead, g, p = z.shape[:-2], self.G, self.p
        z = z.reshape(-1, g // p, p, g // p, p, self.D).permute(0, 1, 3, 2, 4, 5)
        return z.reshape(*lead, self.P, p * p * self.D)

    def unpatchify(self, x):  # [..., P, p*p*D] -> [..., N, D]
        lead, g, p = x.shape[:-2], self.G, self.p
        x = x.reshape(-1, g // p, g // p, p, p, self.D).permute(0, 1, 3, 2, 4, 5)
        return x.reshape(*lead, g * g, self.D)

    def forward(self, x, tau, zc, sigma, drop=None):
        """x [B,T,N,D] noisy tangent clip, tau [B], zc [B,N,D] conditioning frame, sigma [B] aug angle (deg)."""
        B, T = x.shape[:2]
        hz = self.inp_z(self.patchify(zc))[:, None]
        if drop is not None:
            hz = torch.where(drop.view(B, 1, 1, 1), self.null_z.to(hz.dtype), hz)
        h = self.inp_x(self.patchify(x)) + hz + self.pos_s + self.pos_t[:, :T]
        w = h.shape[-1]
        c = self.cond(torch.cat([time_embedding(tau, w), time_embedding(sigma / 90.0, w)], dim=1))
        ck = self.grad_ckpt and self.training and torch.is_grad_enabled()
        n_ck = getattr(self, "ckpt_n", len(self.blocks))  # optional: checkpoint only the first ckpt_n blocks (default all)
        for i, b in enumerate(self.blocks):
            h = checkpoint(b, h, c, use_reentrant=False) if ck and i < n_ck else b(h, c)
        s, b_ = self.out_mod(c)[:, None, None].chunk(2, dim=-1)
        return self.unpatchify(self.out(self.out_norm(h) * (1 + s) + b_))


class XPred(nn.Module):
    """Sampling wrapper for an x-prediction ClipFlowNet (the net outputs the clean clip y^): returns the velocity
    v = (y^ - x) / (1 - tau), (1 - tau) clamped at `clamp`. Drop-in for FrameFlow.net inside FrameFlow.sample (CFG
    works because the `drop` argument is passed through). Used by scripts/train_ak.py (and scripts/review/overfit_ak.py)."""

    def __init__(self, net, clamp=0.05):
        super().__init__()
        self.inner, self.clamp = net, clamp

    def forward(self, x, tau, zc, sigma, drop=None):
        return (self.inner(x, tau, zc, sigma, drop).float() - x.float()) / (1 - tau.view(-1, 1, 1, 1).float()).clamp_min(self.clamp)


class FrameFlow(nn.Module):
    def __init__(self, s_k, aug_max=0.0, aug_p=0.5, cond_drop=0.1, tau_mode="logit", noise_rho=0.0, cons_w=0.0,
                 mode="flow", tau_uniform_frac=0.0, clean_eval=False, **kw):
        super().__init__()
        assert mode in ("flow", "framenet"), mode
        self.cons_w = cons_w  # weight of the frame-consistency (temporal-difference) loss; 0 = off
        self.net = ClipFlowNet(frames=len(s_k), **kw)
        self.register_buffer("s_k", torch.as_tensor(s_k, dtype=torch.float32))
        self.T = len(s_k)
        self.aug_max, self.aug_p, self.cond_drop, self.tau_mode = aug_max, aug_p, cond_drop, tau_mode
        self.noise_rho = noise_rho  # share of the noise variance common to all frames (temporally correlated prior)
        self.mode = mode  # 'flow' (generative, default) | 'framenet' (deterministic regressor, same net at tau=1, x=0)
        self.tau_uniform_frac = tau_uniform_frac  # logit mode: this share of samples gets tau ~ U[0,1] instead; 0 = off
        self.clean_eval = clean_eval  # eval mode (not self.training): no condition dropout / aug in the loss

    def _tan(self, z0, y):  # project each frame of y [B,T,N,D] onto the tangent at z0 [B,N,D]
        B, T = y.shape[:2]
        z = z0[:, None].expand_as(y).reshape(B * T, *z0.shape[1:])
        return tangent(z, y.reshape(B * T, *z0.shape[1:])).view_as(y)

    def target(self, z0, zk):
        B, T = zk.shape[:2]
        z = z0[:, None].expand_as(zk).reshape(B * T, *z0.shape[1:])
        y = log_map(z, zk.reshape(B * T, *z0.shape[1:])).view_as(zk)
        return y / self.s_k[:T].view(1, T, 1, 1)

    def noise(self, z0, T, generator=None):
        e = _randn((z0.shape[0], T, *z0.shape[1:]), z0.device, generator)
        if self.noise_rho > 0:
            c = _randn((z0.shape[0], 1, *z0.shape[1:]), z0.device, generator)
            e = math.sqrt(self.noise_rho) * c + math.sqrt(1 - self.noise_rho) * e
        return self._tan(z0, e)

    def forward(self, z0, zk, mask, generator=None):
        """Per-sample loss. z0 [B,N,D], zk [B,T,N,D], mask [B,T] valid frames. forward = loss (for DDP)."""
        B, T = zk.shape[:2]
        dev = z0.device
        if self.mode == "framenet":
            return self._framenet_loss(z0, zk, mask)
        with torch.autocast(dev.type, enabled=False):
            y = self.target(z0.float(), zk.float())
            x0 = self.noise(z0.float(), T, generator)
            u = torch.randn(B, device=dev, generator=generator) if self.tau_mode == "logit" else None
            tau = torch.sigmoid(u) if u is not None else torch.rand(B, device=dev, generator=generator)
            if self.tau_uniform_frac > 0 and u is not None:  # mixture: logit-normal + uniform (covers the endpoints)
                uni = torch.rand(B, device=dev, generator=generator) < self.tau_uniform_frac
                tau = torch.where(uni, torch.rand(B, device=dev, generator=generator), tau)
            xt = (1 - tau.view(-1, 1, 1, 1)) * x0 + tau.view(-1, 1, 1, 1) * y
            sig = torch.zeros(B, device=dev)
            if self.aug_max > 0:
                on = torch.rand(B, device=dev, generator=generator) < self.aug_p
                sig = torch.where(on, torch.rand(B, device=dev, generator=generator) * self.aug_max, sig)
            zc = torch.where((sig > 0).view(-1, 1, 1), rand_rotate(z0.float(), sig, generator), z0.float())
            drop = torch.rand(B, device=dev, generator=generator) < self.cond_drop
            if self.clean_eval and not self.training:  # clean eval loss; the random draws above are kept (same stream)
                sig, zc, drop = torch.zeros_like(sig), z0.float(), torch.zeros_like(drop)
        v = self.net(xt, tau, zc, sig, drop)
        dv = v.float() - (y - x0)
        err = dv.square().mean(dim=(2, 3))  # [B, T]
        m = mask.float()
        loss = (err * m).sum(1) / m.sum(1).clamp_min(1)
        if self.cons_w > 0:
            # frame-consistency: match frame-to-frame steps of the clean-clip estimate x1 = xt + (1-tau) v to the target's,
            # in the unscaled tangent at z0 (frame 0 = origin). x1 - y = (1-tau) dv, so this penalises temporal
            # differences of the velocity error, weighted by (1-tau)^2, normalised by the mean per-horizon scale.
            s = self.s_k[:T].view(1, T, 1, 1)
            e = (1 - tau.view(-1, 1, 1, 1)) * dv * s / self.s_k[:T].mean()
            d = torch.cat([e[:, :1], e[:, 1:] - e[:, :-1]], 1).square().mean(dim=(2, 3))  # [B, T]
            mp = m * torch.cat([m[:, :1], m[:, :-1]], 1)
            loss = loss + self.cons_w * (d * mp).sum(1) / mp.sum(1).clamp_min(1)
        return loss

    def _regress(self, z0, T, sig=None, zc=None):
        """FrameNet mode: one pass of the net at x = 0, tau = 1 (sigma 0 unless given), no condition dropout. [B,T,N,D]."""
        B, dev = z0.shape[0], z0.device
        x = torch.zeros((B, T, *z0.shape[1:]), device=dev)
        tau = torch.ones(B, device=dev)
        sig = torch.zeros(B, device=dev) if sig is None else sig
        return self.net(x, tau, z0.float() if zc is None else zc, sig, torch.zeros(B, dtype=torch.bool, device=dev))

    def _framenet_loss(self, z0, zk, mask):
        """Masked tangent MSE ||y^ - y||^2 + cons_w x consistency with e = s_k (y^ - y) / mean(s) (frame 0 = origin)."""
        T = zk.shape[1]
        with torch.autocast(z0.device.type, enabled=False):
            y = self.target(z0.float(), zk.float())
        dv = self._regress(z0, T).float() - y
        err = dv.square().mean(dim=(2, 3))  # [B, T]
        m = mask.float()
        loss = (err * m).sum(1) / m.sum(1).clamp_min(1)
        if self.cons_w > 0:
            s = self.s_k[:T].view(1, T, 1, 1)
            e = dv * s / self.s_k[:T].mean()
            d = torch.cat([e[:, :1], e[:, 1:] - e[:, :-1]], 1).square().mean(dim=(2, 3))  # [B, T]
            mp = m * torch.cat([m[:, :1], m[:, :-1]], 1)
            loss = loss + self.cons_w * (d * mp).sum(1) / mp.sum(1).clamp_min(1)
        return loss

    @torch.no_grad()
    def rollout(self, z0, T, **kw):
        """[B,T,N,D]. Joint models (self.T > 1) sample the clip at once; a next-frame model (self.T == 1) is rolled out
        autoregressively: z_{k+1} ~ p(. | z_k), each step a tangent flow at the previous generated frame."""
        if self.T > 1:
            return self.sample(z0, T, **kw)
        z, out = z0.float(), []
        for _ in range(T):
            z = self.sample(z, 1, **kw)[:, 0].float()
            out.append(z)
        return torch.stack(out, 1)

    @torch.no_grad()
    def sample(self, z0, T=None, steps=25, sigma=0.0, guidance=1.0, generator=None, x0=None, temp=1.0, method="euler"):
        """Returns [B, T, N, D] frames on the sphere. sigma: conditioning-aug angle fed to the net (and applied).
        method: 'euler' or 'heun' (2nd order; ~2x network calls per step, last step Euler).
        mode 'framenet': one deterministic pass (steps / guidance / temp / x0 ignored), projected to the tangent at z0."""
        T = T or self.T
        B, dev = z0.shape[0], z0.device
        z0 = z0.float()
        if self.mode == "framenet":
            sig = torch.full((B,), float(sigma), device=dev)
            zc = rand_rotate(z0, sig, generator) if sigma > 0 else z0
            x = self._tan(z0, self._regress(z0, T, sig, zc).float())
        else:
            x = self._flow(z0, T, steps, sigma, guidance, generator, x0, temp, method)
        y = x * self.s_k[:T].view(1, T, 1, 1)
        with torch.autocast(dev.type, enabled=False):
            zz = z0[:, None].expand_as(y).reshape(B * T, *z0.shape[1:])
            return exp_map(zz, y.reshape(B * T, *z0.shape[1:]).float()).view_as(y)

    def _flow(self, z0, T, steps, sigma, guidance, generator, x0, temp, method):
        """Euler / Heun integration of the flow from tau = 0 to 1; returns the tangent clip x [B,T,N,D] (unit scale)."""
        B, dev = z0.shape[0], z0.device
        x = (self.noise(z0, T, generator) if x0 is None else x0) * temp
        sig = torch.full((B,), float(sigma), device=dev)
        zc = rand_rotate(z0, sig, generator) if sigma > 0 else z0
        no = torch.zeros(B, dtype=torch.bool, device=dev)

        def vel(x, t):
            tau = torch.full((B,), t, device=dev)
            v = self.net(x, tau, zc, sig, no).float()
            if guidance != 1.0:
                vu = self.net(x, tau, zc, sig, ~no).float()
                v = vu + guidance * (v - vu)
            return v

        dt = 1.0 / steps
        for i in range(steps):
            v1 = vel(x, i * dt)
            if method == "heun" and i < steps - 1:
                xp = self._tan(z0, x + v1 * dt)
                v2 = vel(xp, (i + 1) * dt)
                x = self._tan(z0, x + 0.5 * (v1 + v2) * dt)
            else:
                x = self._tan(z0, x + v1 * dt)
        return x
