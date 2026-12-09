"""FrameFlow-CAR: chunked autoregressive flow matching for image-to-video in the SE2 latent space (Animal Kingdom).

The clip (frames 1..T after the given frame 0) is generated in chunks of C frames (default C = 4, T = 32 -> 8 chunks).
Chunk j covers frames 4j+1 .. 4j+C. It is generated JOINTLY (space-time attention over its C frames) and conditioned on
a context of 1 + n_ctx frames: the first frame z0 and the n_ctx frames right before the chunk (frame indices < 0 are
clamped to 0, so chunk 0 sees z0 repeated).

  anchor   a = last context frame (frame 4j)               every chunk lives in the tangent plane at its anchor
  target   y_i = log_a(z_{4j+i}) / s_i,  i = 1..C          s_i = mean angle at horizon i (unit-scale tangent)
  source   x0_i = sigma P_a(rho e + sqrt(1 - rho^2) e_i)   e shared by the chunk's frames (Vinayak's rho: corr = rho^2)
  path     x_tau = (1 - tau) x0 + tau y                     tau shared by the chunk's frames
  net      y^ = net(context, x_tau, tau, j, sigma_ctx)      X-PREDICTION of the chunk's clean tangent frames
  sample   Heun from tau = 0 to 1 per chunk with classifier-free guidance on the context, z^ = exp_a(s_i P_a(y)),
           then the next chunk's context is built from the generated frames (autoregressive over chunks).

Context noise augmentation (training): the context frames other than z0 are rotated by sigma_ctx degrees along a random
tangent direction (sigma_ctx is a conditioning input; a knob at sampling time), so the model is not thrown by its own
slightly-off frames when it continues a generated clip.

Network: factorised space-time transformer (STBlock from spherevideo/frameflow.py, alternating attention within a frame
and across the 1 + n_ctx + C frames of one token position), 256 tokens per frame (no token merge), adaLN conditioning
c = MLP(tau) + MLP(sigma_ctx) + chunk-index embedding. Context frames enter through their own linear embedding of the
raw sphere latent; the noisy chunk frames through another; a learned per-slot temporal embedding tells the slots apart.
Classifier-free guidance: all context tokens are replaced by a learned null for the rows in `drop`.
"""
import math

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from halfsphere.geometry import exp_map, tangent
from spherevideo.framenet import time_embedding
from spherevideo.frameflow import STBlock


def tau_grid(steps, power=2.0):
    return [(i / steps) ** power for i in range(steps + 1)]


def ctx_index(j, C, n_ctx):
    """frame indices (in the clip, 0 = given frame) of the context of chunk j: [0, 4j-n_ctx+1, .., 4j], clamped at 0."""
    last = C * j
    return [0] + [max(0, last - n_ctx + 1 + i) for i in range(n_ctx)]


class FrameFlowCAR(nn.Module):
    def __init__(self, s_k, C=4, n_ctx=4, token_dim=384, n_tokens=256, width=768, depth=8, heads=12, mlp_ratio=4.0,
                 grad_ckpt=False, head_init="normal", max_chunks=64):
        super().__init__()
        assert head_init in ("normal", "zero")
        self.register_buffer("s_k", torch.as_tensor(s_k, dtype=torch.float32))  # [T] radians, horizon k -> s_k[k-1]
        assert len(s_k) >= C
        self.C, self.n_ctx, self.N = C, n_ctx, n_tokens
        self.F = 1 + n_ctx + C  # frame slots: [z0, ctx_1..ctx_n, x_1..x_C]
        self.grad_ckpt = grad_ckpt
        self.inp_c = nn.Linear(token_dim, width)  # context frames (raw sphere latents)
        self.inp_x = nn.Linear(token_dim, width)  # noisy tangent chunk frames
        self.null_c = nn.Parameter(torch.zeros(1, 1, 1, width))  # CFG null (replaces every context token)
        self.pos_s = nn.Parameter(torch.randn(1, 1, n_tokens, width) * 0.02)
        self.pos_t = nn.Parameter(torch.randn(1, self.F, 1, width) * 0.02)
        self.temb = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width))
        self.semb = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width))
        self.jemb = nn.Embedding(max_chunks, width)
        self.blocks = nn.ModuleList([STBlock(width, heads, "st"[i % 2], mlp_ratio) for i in range(2 * depth)])
        self.out_norm = nn.LayerNorm(width, elementwise_affine=False)
        self.out_mod = nn.Linear(width, 2 * width)
        self.out = nn.Linear(width, token_dim)  # "head" (own LR group in the trainer)
        nn.init.zeros_(self.out_mod.weight)
        nn.init.zeros_(self.out_mod.bias)
        nn.init.zeros_(self.out.bias)
        nn.init.zeros_(self.jemb.weight)
        if head_init == "zero":
            nn.init.zeros_(self.out.weight)
        else:
            nn.init.normal_(self.out.weight, std=0.02)

    @property
    def s_c(self):  # [C] horizon scales of the chunk's frames (relative to the anchor)
        return self.s_k[:self.C]

    def forward(self, ctx, x, tau, j, sig, drop=None):
        """ctx [B,1+n_ctx,N,D] context latents (z0 first, anchor last), x [B,C,N,D] noisy tangent chunk at the anchor,
        tau [B], j [B] chunk index, sig [B] context-noise angle (deg), drop [B] bool (True = null context) or None
        -> raw head output y^ [B,C,N,D] fp32 (clean unit-scale tangent estimate, not yet projected)."""
        B = x.shape[0]
        hc = self.inp_c(ctx)
        if drop is not None:
            hc = torch.where(drop.view(B, 1, 1, 1), self.null_c.to(hc.dtype), hc)
        h = torch.cat([hc, self.inp_x(x)], dim=1) + self.pos_s + self.pos_t
        w = h.shape[-1]
        c = self.temb(time_embedding(tau, w)) + self.semb(time_embedding(sig.float() / 90.0, w)) + self.jemb(j)
        ck = self.grad_ckpt and self.training and torch.is_grad_enabled()
        for b in self.blocks:
            h = checkpoint(b, h, c, use_reentrant=False) if ck else b(h, c)
        h = h[:, 1 + self.n_ctx:]
        s, b_ = self.out_mod(c)[:, None, None].chunk(2, dim=-1)
        return self.out(self.out_norm(h) * (1 + s) + b_).float()

    # ------------------------------------------------------------------------------------------------ geometry
    @staticmethod
    def tan(a, v):
        """project v [B,C,N,D] onto the tangent plane at a [B,N,D] (fp32)."""
        B, C = v.shape[:2]
        ar = a.float()[:, None].expand(B, C, *a.shape[1:]).reshape(B * C, *a.shape[1:])
        return tangent(ar, v.float().reshape(B * C, *v.shape[2:])).view(v.shape)

    def to_sphere(self, a, y):
        """unit-scale tangent chunk y [B,C,N,D] at anchor a [B,N,D] -> sphere latents [B,C,N,D] (fp32)."""
        B, C = y.shape[:2]
        with torch.autocast(a.device.type, enabled=False):
            yt = self.tan(a, y) * self.s_c.view(1, C, 1, 1)
            ar = a.float()[:, None].expand(B, C, *a.shape[1:]).reshape(B * C, *a.shape[1:])
            return exp_map(ar, yt.reshape(B * C, *y.shape[2:])).view(y.shape)

    def noise(self, a, rho, sigma=1.0, generator=None, shared=None):
        """x0 [B,C,N,D]: per frame rho * shared + sqrt(1 - rho^2) * own (Vinayak's rho; corr between frames rho^2),
        projected onto the tangent at the anchor a [B,N,D]. shared [B,1,N,D] may be passed (e.g. one per clip)."""
        B, C = a.shape[0], self.C
        shp = (B, C, *a.shape[1:])
        own = torch.randn(shp, device=a.device, generator=generator)
        if shared is None:
            shared = torch.randn((B, 1, *a.shape[1:]), device=a.device, generator=generator)
        e = rho * shared + math.sqrt(max(0.0, 1 - rho * rho)) * own
        return sigma * self.tan(a, e)

    # ------------------------------------------------------------------------------------------------ sampling
    def xpred(self, ctx, a, x, j, sig, t, guidance=1.0):
        B, dev = x.shape[0], x.device
        tau = torch.full((B,), float(t), device=dev)
        no = torch.zeros(B, dtype=torch.bool, device=dev)
        with torch.autocast(dev.type, dtype=torch.bfloat16):
            if guidance == 1.0:
                yh = self(ctx, x, tau, j, sig, no)
            else:
                cat = lambda v: torch.cat([v, v])
                yh = self(cat(ctx), cat(x), cat(tau), cat(j), cat(sig), torch.cat([no, ~no]))
        yh = yh.float()
        if guidance != 1.0:
            yc, yu = yh[:B], yh[B:]
            yh = yu + guidance * (yc - yu)
        return self.tan(a, yh)

    @torch.no_grad()
    def sample_chunk(self, ctx, j, x0, sig=0.0, steps=30, guidance=1.5, grid_power=2.0, method="heun", clamp=1e-4):
        """one chunk: ctx [B,1+n_ctx,N,D], j [B], x0 [B,C,N,D] -> (sphere latents [B,C,N,D], tangent sample [B,C,N,D])."""
        a = ctx[:, -1].float()
        sg = torch.full((x0.shape[0],), float(sig), device=x0.device)
        x = self.tan(a, x0)
        ts = tau_grid(steps, grid_power)
        for i in range(steps):
            t0, t1 = ts[i], ts[i + 1]
            dt = t1 - t0
            v1 = (self.xpred(ctx, a, x, j, sg, t0, guidance) - x) / max(1.0 - t0, clamp)
            xe = x + dt * v1
            if method == "heun" and i < steps - 1:
                v2 = (self.xpred(ctx, a, xe, j, sg, t1, guidance) - xe) / max(1.0 - t1, clamp)
                x = x + 0.5 * dt * (v1 + v2)
            else:
                x = xe
            x = self.tan(a, x)
        return self.to_sphere(a, x), x

    @torch.no_grad()
    def rollout(self, z0, T, noise_fn, sig=0.0, **kw):
        """z0 [B,N,D] -> generated frames 1..T [B,T,N,D] (fp32), chunk by chunk. noise_fn(j, anchor [B,N,D]) -> x0."""
        C = self.C
        assert T % C == 0
        frames = [z0.float()]
        for j in range(T // C):
            ctx = torch.stack([frames[i] for i in ctx_index(j, C, self.n_ctx)], 1)
            jj = torch.full((z0.shape[0],), j, device=z0.device, dtype=torch.long)
            zc, _ = self.sample_chunk(ctx, jj, noise_fn(j, ctx[:, -1]), sig=sig, **kw)
            frames += list(zc.unbind(1))
        return torch.stack(frames[1:], 1)
