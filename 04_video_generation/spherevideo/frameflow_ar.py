"""FrameFlow-AR: autoregressive flow-matching image-to-video in the SE2 latent space (VIBE / DAR-style).

The structure follows the VIBE music model (vibe repo: src/model/vibe_v2m.py, src/modules/locdit/local_dit.py,
src/modules/locdit/unified_cfm.py), with VIDEO FRAMES as the autoregressive steps instead of audio patches:

  planner (VIBE's causal LM / "AR head")   a causal factorised space-time transformer over frames 0..t
                                            -> a per-token context c_t used to generate frame t+1
  head    (VIBE's LocDiT)                   a small DiT over the 256 tokens of frame t+1 that maps the noisy frame
                                            x_tau + [c_t, previous frame, tau, frame index] to the flow velocity

Representation (as FrameFlow / FrameNet-PF): frame k is the unit-scale tangent y_k = log_z0(z_k) / s_k at the first
frame z0 (s_k = mean angle at horizon k); frame 0 enters the planner through its own projection of z0.

  source   x0 = P_z0(eps), eps ~ N(0, I)          (sigma = 1; y is ~unit RMS per element)
  path     x_tau = (1 - tau) x0 + tau y_{t+1}     tau = 0 noise, tau = 1 data   (VIBE uses the mirrored convention)
  target   v = y_{t+1} - x0                        loss = ||v^ - v||^2 (velocity MSE, as VIBE's UnifiedCFM)
  pred     'x' (default): the head outputs y^ (clean frame; + the previous frame when head_residual) and
                          v^ = (y^ - x_tau) / max(1 - tau, xclamp); the target uses the same clamped denominator,
                          v = (y - x_tau) / max(1 - tau, xclamp) (= y - x0 for 1 - tau >= xclamp), as JiT;
           'v'          : the head outputs v^ (VIBE's target), y^ = x_tau + (1 - tau) v^.
  sample   for t = 0..T-1: planner step (KV cache) -> c_t -> Heun on a front-loaded tau grid from fresh noise with
           classifier-free guidance on c_t -> y_{t+1}; finally z_k = exp_z0(s_k P_z0(y_k)).

Teacher forcing: the planner sees the TRUE frames 0..T-1 (after optional context-noise augmentation, sigma fed to the
planner as a conditioning scalar), the head sees the same (noised) previous frame. Classifier-free guidance: the
planner context is replaced by a learned null for a random subset of head rows (VIBE zeroes mu instead).

Causality: spatial attention is within a frame, temporal attention is causal across frames, adaLN conditioning is per
frame (frame index + the per-window context-noise level); so c_t depends only on frames 0..t. The head for frame t+1
gets c_t and frame t only. `_selftest()` (python -m spherevideo.frameflow_ar) checks this and the KV cache numerically.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from halfsphere.geometry import exp_map
from spherevideo.frameflow import _randn
from spherevideo.framenet import time_embedding
from spherevideo.framenet_pf import Block
from spherevideo.predict import log_map


def tau_grid(steps, power=2.0):
    """tau_i = (i / steps)^power, i = 0..steps (power > 1: small steps near tau = 0, where the sample commits;
    plays the role of VIBE's sway sampling, which also concentrates steps at the noise end)."""
    return [(i / steps) ** power for i in range(steps + 1)]


def tan_at(z0, x):
    """Project x [B*M, N, D] or [B, M, N, D] (rows grouped per b) onto the tangent plane at z0 [B, N, D]."""
    B, L = z0.shape[0], z0[0].numel()
    xf = x.reshape(B, -1, L)
    zf = z0.reshape(B, 1, L).to(xf.dtype)
    coef = (xf * zf).sum(-1, keepdim=True) / (zf * zf).sum(-1, keepdim=True)
    return (xf - coef * zf).view(x.shape)


def patchify(x, p, grid=16):
    """[..., grid^2, D] -> [..., (grid/p)^2, p*p*D] (identity for p = 1; layout as spherevideo.frameflow)."""
    if p == 1:
        return x
    lead, D = x.shape[:-2], x.shape[-1]
    x = x.reshape(-1, grid // p, p, grid // p, p, D).permute(0, 1, 3, 2, 4, 5)
    return x.reshape(*lead, (grid // p) ** 2, p * p * D)


def unpatchify(x, p, D, grid=16):
    """inverse of patchify: [..., (grid/p)^2, p*p*D] -> [..., grid^2, D]."""
    if p == 1:
        return x
    lead = x.shape[:-2]
    x = x.reshape(-1, grid // p, grid // p, p, p, D).permute(0, 1, 3, 2, 4, 5)
    return x.reshape(*lead, grid * grid, D)


def mlp_emb(w):
    return nn.Sequential(nn.Linear(w, w), nn.SiLU(), nn.Linear(w, w))


# ============================================================================================================ planner
class CAttn(nn.Module):
    """qk-norm multi-head attention (as spherevideo.frameflow.Attn) with an optional causal mask and a KV-cache step."""

    def __init__(self, dim, heads):
        super().__init__()
        self.h = heads
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.qn = nn.RMSNorm(dim // heads)
        self.kn = nn.RMSNorm(dim // heads)

    def _qkv(self, x):
        B, N, C = x.shape
        q, k, v = self.qkv(x).view(B, N, 3, self.h, C // self.h).permute(2, 0, 3, 1, 4)  # each [B, h, N, hd]
        return self.qn(q).to(v.dtype), self.kn(k).to(v.dtype), v

    def forward(self, x, causal=False):
        B, N, C = x.shape
        q, k, v = self._qkv(x)
        o = F.scaled_dot_product_attention(q, k, v, is_causal=causal)
        return self.proj(o.transpose(1, 2).reshape(B, N, C))

    def step(self, x, cache):
        """x [B', 1, C] = the newest position; cache {'k', 'v'} [B', h, t, hd] of the earlier positions (updated in
        place). The new query attends to all cached positions + itself (= the causal mask's last row)."""
        B, N, C = x.shape
        q, k, v = self._qkv(x)
        if "k" in cache:
            k = torch.cat([cache["k"], k], dim=2)
            v = torch.cat([cache["v"], v], dim=2)
        cache["k"], cache["v"] = k, v
        o = F.scaled_dot_product_attention(q, k, v)
        return self.proj(o.transpose(1, 2).reshape(B, N, C))


class PBlock(nn.Module):
    """adaLN-Zero block with PER-FRAME conditioning c [B, T, C]; axis 's' = attention within a frame, 't' = causal
    attention across frames (per token position)."""

    def __init__(self, dim, heads, axis, mlp_ratio=4.0):
        super().__init__()
        assert axis in ("s", "t")
        self.axis = axis
        self.n1 = nn.LayerNorm(dim, elementwise_affine=False)
        self.attn = CAttn(dim, heads)
        self.n2 = nn.LayerNorm(dim, elementwise_affine=False)
        self.mlp = nn.Sequential(nn.Linear(dim, int(dim * mlp_ratio)), nn.GELU(approximate="tanh"), nn.Linear(int(dim * mlp_ratio), dim))
        self.mod = nn.Linear(dim, 6 * dim)
        nn.init.zeros_(self.mod.weight)
        nn.init.zeros_(self.mod.bias)

    def forward(self, h, c):
        return self._fwd(h, c)

    def _fwd(self, h, c):  # h [B, T, P, C], c [B, T, C]
        B, T, P, C = h.shape
        s1, b1, g1, s2, b2, g2 = self.mod(c)[:, :, None].chunk(6, dim=-1)  # each [B, T, 1, C]
        x = self.n1(h) * (1 + s1) + b1
        if self.axis == "s":
            a = self.attn(x.reshape(B * T, P, C)).view(B, T, P, C)
        else:
            a = self.attn(x.transpose(1, 2).reshape(B * P, T, C), causal=True).view(B, P, T, C).transpose(1, 2)
        h = h + g1 * a
        return h + g2 * self.mlp(self.n2(h) * (1 + s2) + b2)

    def step(self, h, c, cache):
        """one new frame: h [B, 1, P, C], c [B, 1, C]; temporal blocks read / extend their KV cache."""
        if self.axis == "s":
            return self._fwd(h, c)  # (bypasses a compiled __call__: no recompiles for the T = 1 shapes)
        B, _, P, C = h.shape
        s1, b1, g1, s2, b2, g2 = self.mod(c)[:, :, None].chunk(6, dim=-1)
        x = self.n1(h) * (1 + s1) + b1
        a = self.attn.step(x.transpose(1, 2).reshape(B * P, 1, C), cache).view(B, P, 1, C).transpose(1, 2)
        h = h + g1 * a
        return h + g2 * self.mlp(self.n2(h) * (1 + s2) + b2)


class Planner(nn.Module):
    """Causal factorised space-time transformer over frames 0..T-1 -> context c_t [N, ctx_dim] per frame t
    (c_t is used to generate frame t+1). Frame 0 = z0 via inp_z0; frames t >= 1 = unit tangents y_t via inp_y."""

    def __init__(self, token_dim=384, grid=16, frames=32, patch=1, width=768, depth=8, heads=12, ctx_dim=768,
                 mlp_ratio=4.0, grad_ckpt=False):
        super().__init__()
        assert grid % patch == 0
        self.T, self.p, self.grid, self.ctx_dim = frames, patch, grid, ctx_dim
        self.grad_ckpt = grad_ckpt
        pd = token_dim * patch * patch
        P = (grid // patch) ** 2
        self.inp_z0 = nn.Linear(pd, width)
        self.inp_y = nn.Linear(pd, width)
        self.pos_s = nn.Parameter(torch.randn(1, 1, P, width) * 0.02)
        self.pos_t = nn.Parameter(torch.randn(1, frames, 1, width) * 0.02)
        self.femb = mlp_emb(width)  # frame index t / T
        self.semb = mlp_emb(width)  # context-noise level of the window
        self.blocks = nn.ModuleList([PBlock(width, heads, "st"[i % 2], mlp_ratio) for i in range(2 * depth)])
        self.out_norm = nn.LayerNorm(width, elementwise_affine=False)
        self.out_mod = nn.Linear(width, 2 * width)
        self.out = nn.Linear(width, patch * patch * ctx_dim)
        nn.init.zeros_(self.out_mod.weight)
        nn.init.zeros_(self.out_mod.bias)

    def cond(self, t_idx, sig):
        """t_idx [T'] frame indices, sig [B] context-noise std -> per-frame conditioning [B, T', C]."""
        W = self.pos_s.shape[-1]
        return self.femb(time_embedding(t_idx.float() / self.T, W))[None] + self.semb(time_embedding(sig.float(), W))[:, None]

    def _out(self, h, c):  # h [B, T', P, C] -> [B, T', N, ctx_dim]
        s, b = self.out_mod(c)[:, :, None].chunk(2, dim=-1)
        return unpatchify(self.out(self.out_norm(h) * (1 + s) + b), self.p, self.ctx_dim, self.grid)

    def forward(self, z0, ys, sig):
        """z0 [B, N, D], ys [B, T'-1, N, D] (frames 1..T'-1, may be None / empty), sig [B] -> c [B, T', N, ctx_dim]."""
        h = self.inp_z0(patchify(z0, self.p, self.grid))[:, None]
        if ys is not None and ys.shape[1] > 0:
            h = torch.cat([h, self.inp_y(patchify(ys, self.p, self.grid))], 1)
        Tn = h.shape[1]
        assert Tn <= self.T, (Tn, self.T)
        h = h + self.pos_s + self.pos_t[:, :Tn]
        c = self.cond(torch.arange(Tn, device=h.device), sig)
        ck = self.grad_ckpt and self.training and torch.is_grad_enabled()
        for b in self.blocks:
            h = checkpoint(b, h, c, use_reentrant=False) if ck else b(h, c)
        return self._out(h, c)

    def new_cache(self):
        return [dict() for _ in self.blocks]

    def step(self, x, t, sig, cache):
        """frame t only (x = z0 for t = 0, else y_t) given the cache of frames < t -> c_t [B, N, ctx_dim]."""
        assert t < self.T, (t, self.T)
        inp = self.inp_z0 if t == 0 else self.inp_y
        h = inp(patchify(x, self.p, self.grid))[:, None] + self.pos_s + self.pos_t[:, t:t + 1]
        c = self.cond(torch.full((1,), t, device=x.device), sig)
        for b, cc in zip(self.blocks, cache):
            h = b.step(h, c, cc)
        return self._out(h, c)[:, 0]


class FSQ(nn.Module):
    """VIBE's ScalarQuantizationLayer (vibe: src/modules/layers/scalar_quantization_layer.py): Linear -> tanh -> round to
    `scale` levels per side (straight-through) -> Linear. Optional bottleneck on the planner context."""

    def __init__(self, dim, latent=256, scale=9):
        super().__init__()
        self.inp, self.out, self.scale = nn.Linear(dim, latent), nn.Linear(latent, dim), scale

    def forward(self, h):
        h = torch.tanh(self.inp(h))
        h = h + (torch.round(h * self.scale) / self.scale - h).detach()
        return self.out(h)


# ============================================================================================================ head
class LocalHead(nn.Module):
    """LocDiT-style next-frame head over the 256 tokens of frame t+1.

    tokens  h = inp_x(x_tau) + inp_prev(prev) + inp_c(c_t or learned null) + pos      (spatially aligned: one token
            each; VIBE instead concatenates [mu + t, prev patch, x] along the sequence and reads the x positions)
    adaLN   c = MLP(tau) + MLP(frame index (t+1) / T) + Linear(mean_tokens inp_c(c_t))     (VIBE: mu + t token)
    `depth` adaLN-Zero blocks (spherevideo.framenet_pf.Block), adaLN output norm, linear head `out` -> token_dim."""

    def __init__(self, token_dim=384, n_tokens=256, width=768, depth=6, heads=12, ctx_dim=768, frames=32, mlp_ratio=4.0,
                 grad_ckpt=False, head_init="zero"):
        super().__init__()
        assert head_init in ("zero", "normal")
        self.T, self.grad_ckpt = frames, grad_ckpt
        self.inp_x = nn.Linear(token_dim, width)
        self.inp_prev = nn.Linear(token_dim, width)
        self.inp_c = nn.Linear(ctx_dim, width)
        self.null_c = nn.Parameter(torch.zeros(1, n_tokens, ctx_dim))  # CFG null context (replaces c_t)
        self.pos = nn.Parameter(torch.randn(1, n_tokens, width) * 0.02)
        self.temb = mlp_emb(width)
        self.kemb = mlp_emb(width)
        self.cpool = nn.Linear(width, width)
        self.blocks = nn.ModuleList([Block(width, heads, mlp_ratio) for _ in range(depth)])
        self.out_norm = nn.LayerNorm(width, elementwise_affine=False)
        self.out_mod = nn.Linear(width, 2 * width)
        self.out = nn.Linear(width, token_dim)  # "output head" (own LR group in the trainer)
        nn.init.zeros_(self.out_mod.weight)
        nn.init.zeros_(self.out_mod.bias)
        nn.init.zeros_(self.out.bias)
        if head_init == "zero":
            nn.init.zeros_(self.out.weight)
        else:
            nn.init.normal_(self.out.weight, std=0.02)

    def forward(self, x, tau, ctx, prev, j, drop):
        """x, prev [R, N, D]; tau [R]; ctx [R, N, ctx_dim]; j [R] target frame index 1..T; drop [R] bool (null ctx).
        -> raw output [R, N, D] float32. `drop` is always applied with torch.where, so null_c is in every graph."""
        ctx = torch.where(drop.view(-1, 1, 1), self.null_c.to(ctx.dtype), ctx)
        hc = self.inp_c(ctx)
        h = self.inp_x(x) + self.inp_prev(prev) + hc + self.pos
        W = h.shape[-1]
        c = self.temb(time_embedding(tau, W)) + self.kemb(time_embedding(j.float() / self.T, W)) + self.cpool(hc.mean(1))
        ck = self.grad_ckpt and self.training and torch.is_grad_enabled()
        for b in self.blocks:
            h = checkpoint(b, h, c, use_reentrant=False) if ck else b(h, c)
        s, b_ = self.out_mod(c)[:, None].chunk(2, dim=-1)
        return self.out(self.out_norm(h) * (1 + s) + b_).float()


# ============================================================================================================ model
class FrameFlowAR(nn.Module):
    def __init__(self, s_k, token_dim=384, grid=16, width=768, depth=8, heads=12, patch=1, head_width=768, head_depth=6,
                 head_heads=12, pred="x", head_residual=True, head_init="zero", ctx_fsq=0, fsq_scale=9, grad_ckpt=True,
                 xclamp=0.05, amp=True):
        super().__init__()
        assert pred in ("x", "v"), pred
        self.register_buffer("s_k", torch.as_tensor(s_k, dtype=torch.float32))  # [T] radians, horizon k -> s_k[k-1]
        self.T = len(s_k)
        self.pred, self.head_residual, self.xclamp, self.amp = pred, bool(head_residual), xclamp, amp
        self.planner = Planner(token_dim, grid, self.T, patch, width, depth, heads, head_width, grad_ckpt=grad_ckpt)
        self.fsq = FSQ(head_width, ctx_fsq, fsq_scale) if ctx_fsq > 0 else None
        self.head = LocalHead(token_dim, grid * grid, head_width, head_depth, head_heads, head_width, self.T,
                              grad_ckpt=grad_ckpt, head_init=head_init)

    def _ac(self, dev):
        return torch.autocast(dev.type, dtype=torch.bfloat16, enabled=self.amp and dev.type == "cuda")

    # ------------------------------------------------------------------------------------------- geometry
    def target(self, z0, zt):
        """z0 [B, N, D], zt [B, T', N, D] (frames 1..T') -> unit-scale tangents y [B, T', N, D] (float32)."""
        with torch.autocast(z0.device.type, enabled=False):
            B, Tn = zt.shape[:2]
            z = z0.float()[:, None].expand_as(zt).reshape(B * Tn, *z0.shape[1:])
            y = log_map(z, zt.float().reshape(B * Tn, *z0.shape[1:])).view(zt.shape)
            return y / self.s_k[:Tn].view(1, Tn, 1, 1)

    def to_sphere(self, z0, y, k):
        """z0 [B, N, D], y [B, M, N, D] unit tangents of frames k [B, M] (1..T) -> z [B, M, N, D] on the sphere."""
        with torch.autocast(z0.device.type, enabled=False):
            B, M = y.shape[:2]
            yt = tan_at(z0.float(), y.float()) * self.s_k[k - 1].view(B, M, 1, 1)
            z = z0.float()[:, None].expand_as(yt).reshape(B * M, *z0.shape[1:])
            return exp_map(z, yt.reshape(B * M, *z0.shape[1:])).view(yt.shape)

    def prev_frames(self, y_in):
        """y_in [B, T'-1, N, D] (frames 1..T'-1, unit scale of their own horizon) -> the head's previous-frame input
        for targets 1..T' [B, T', N, D]: frame t rescaled to the units of frame t+1 (s_t / s_{t+1}); target 1 gets
        y_0 = 0 (frame 0 is the origin of the tangent plane). 'Copy the previous frame' is the identity map."""
        Tm = y_in.shape[1]
        r = (self.s_k[:Tm] / self.s_k[1:Tm + 1]).view(1, Tm, 1, 1)
        return torch.cat([torch.zeros_like(y_in[:, :1]), y_in * r], 1)

    # ------------------------------------------------------------------------------------------- networks
    def context(self, z0, y_in, sig):
        """teacher-forced planner: z0 [B, N, D], y_in [B, T'-1, N, D], sig [B] -> c [B, T', N, ctx] (c_t -> frame t+1)."""
        with self._ac(z0.device):
            c = self.planner(z0, y_in, sig)
            return self.fsq(c) if self.fsq is not None else c

    def ctx_step(self, x, t, sig, cache):
        with self._ac(x.device):
            c = self.planner.step(x, t, sig, cache)
            return self.fsq(c) if self.fsq is not None else c

    def head_out(self, x, tau, ctx, prev, j, drop, z0):
        """head rows R = B0 * M (grouped per z0 row): x, prev [R, N, D] f32 tangents, tau [R], ctx [R, N, ctx], j [R],
        drop [R], z0 [B0, N, D] -> (y^, v^) [R, N, D] float32, both on the tangent plane at z0."""
        with self._ac(x.device):
            raw = self.head(x, tau, ctx, prev, j, drop)
        with torch.autocast(x.device.type, enabled=False):
            raw, x = raw.float(), x.float()
            tb = tau.float().view(-1, 1, 1)
            if self.pred == "x":
                yh = tan_at(z0, raw + prev.float() if self.head_residual else raw)
                vh = (yh - x) / (1 - tb).clamp_min(self.xclamp)
            else:
                vh = tan_at(z0, raw)
                yh = x + (1 - tb) * vh
        return yh, vh

    # ------------------------------------------------------------------------------------------- training
    def train_rows(self, z0, y, sel, sig, tau, drop, generator=None):
        """Teacher-forced training rows.
        z0 [B, N, D]; y [B, T, N, D] targets (frames 1..T, unit tangents); sel [B, H] long target indices t in 0..T-1
        (row t generates frame t+1 from c_t and frame t); sig [B] context-noise std; tau, drop [B, R, H].
        Returns {'yh', 'vh', 'v': [B, R, H, N, D] f32, 'y': [B, H, N, D] targets of sel}."""
        B, T = y.shape[:2]
        R, H = tau.shape[1:]
        N, D = z0.shape[1:]
        z0, y = z0.float(), y.float()
        with torch.autocast(z0.device.type, enabled=False):
            y_in = y[:, :T - 1]  # planner inputs = frames 1..T-1 (frame T is only a target)
            if bool((sig > 0).any()):
                y_in = y_in + sig.view(-1, 1, 1, 1) * tan_at(z0, _randn(y_in.shape, z0.device, generator))
            prev = self.prev_frames(y_in)  # [B, T, N, D]
        ctx = self.context(z0, y_in, sig)  # [B, T, N, ctx]
        bi = torch.arange(B, device=z0.device)[:, None]

        def rep(a):  # [B, T, ...] -> rows [B*R*H, ...] ordered (b, r, h)
            a = a[bi, sel]
            return a[:, None].expand(B, R, *a.shape[1:]).reshape(B * R * H, *a.shape[2:])

        c_r, p_r, y_r = rep(ctx), rep(prev), rep(y)
        with torch.autocast(z0.device.type, enabled=False):
            x0 = tan_at(z0, _randn(y_r.shape, z0.device, generator))
            tr = tau.reshape(-1).float()
            xt = (1 - tr.view(-1, 1, 1)) * x0 + tr.view(-1, 1, 1) * y_r
        j = (sel + 1)[:, None].expand(B, R, H).reshape(-1)
        yh, vh = self.head_out(xt, tr, c_r, p_r, j, drop.reshape(-1), z0)
        with torch.autocast(z0.device.type, enabled=False):
            if self.pred == "x":  # same clamped denominator as v^ (= y - x0 wherever 1 - tau >= xclamp), so the optimum is y^ = y
                v = (y_r - xt) / (1 - tr.view(-1, 1, 1)).clamp_min(self.xclamp)
            else:
                v = y_r - x0
        sh = (B, R, H, N, D)
        return {"yh": yh.view(sh), "vh": vh.view(sh), "v": v.view(sh), "y": y[bi, sel]}

    # ------------------------------------------------------------------------------------------- sampling
    @torch.no_grad()
    def sample_frame(self, z0, ctx, prev, j, steps=30, guidance=1.5, generator=None, temp=1.0, method="heun", power=2.0,
                     cfg_zero_star=False):
        """One frame: z0, prev [B, N, D], ctx [B, N, ctx], j int -> y_j [B, N, D] (unit tangent at z0)."""
        B, dev = z0.shape[0], z0.device
        x = tan_at(z0, _randn(z0.shape, dev, generator)) * temp
        jv = torch.full((B,), j, device=dev, dtype=torch.long)
        cfg = guidance != 1.0
        if cfg:  # conditional rows then unconditional rows (null context; same noisy frame, same previous frame)
            ctx2, prev2, z02, j2 = torch.cat([ctx, ctx]), torch.cat([prev, prev]), torch.cat([z0, z0]), torch.cat([jv, jv])
            drop = torch.cat([torch.zeros(B, dtype=torch.bool, device=dev), torch.ones(B, dtype=torch.bool, device=dev)])
        else:
            drop = torch.zeros(B, dtype=torch.bool, device=dev)
        n_zero = max(1, int((steps + 1) * 0.04)) if cfg_zero_star else 0  # VIBE: zero velocity for the first ~4% steps

        def vel(x, t, i):
            if i < n_zero:
                return torch.zeros_like(x)
            if not cfg:
                return self.head_out(x, torch.full((B,), t, device=dev), ctx, prev, jv, drop, z0)[1]
            v = self.head_out(torch.cat([x, x]), torch.full((2 * B,), t, device=dev), ctx2, prev2, j2, drop, z02)[1]
            vc, vu = v[:B], v[B:]
            if cfg_zero_star:  # CFG-Zero* (vibe: src/modules/locdit/unified_cfm.py, optimized_scale)
                st = (vc * vu).flatten(1).sum(1) / (vu.square().flatten(1).sum(1) + 1e-8)
                vu = vu * st.view(-1, 1, 1)
            return vu + guidance * (vc - vu)

        g = tau_grid(steps, power)
        for i in range(steps):
            dt = g[i + 1] - g[i]
            v1 = vel(x, g[i], i)
            if method == "heun" and i < steps - 1:
                xp = tan_at(z0, x + dt * v1)
                v2 = vel(xp, g[i + 1], i + 1)
                x = tan_at(z0, x + 0.5 * dt * (v1 + v2))
            else:
                x = tan_at(z0, x + dt * v1)
        return x

    @torch.no_grad()
    def sample(self, z0, T=None, steps=30, guidance=1.5, generator=None, temp=1.0, method="heun", power=2.0,
               ctx_sigma=0.0, kv_cache=True, cfg_zero_star=False, return_tangent=False):
        """Autoregressive rollout. z0 [B, N, D] -> frames 1..T on the sphere [B, T, N, D] (float32).
        `generator`: None, one torch.Generator, or a list of B generators (row b's noise depends only on generator b).
        ctx_sigma: context-noise std applied to the generated frames before they are fed back (0 = clean)."""
        T = T or self.T
        assert T <= self.T
        B, dev = z0.shape[0], z0.device
        z0 = z0.float()
        sig = torch.full((B,), float(ctx_sigma), device=dev)
        cache = self.planner.new_cache() if kv_cache else None
        ys, y_ins = [], []
        prev = torch.zeros_like(z0)
        for t in range(T):  # generate frame t+1 from frames 0..t
            if t == 0:
                x_in = z0
            else:
                x_in = ys[-1]
                if ctx_sigma > 0:
                    x_in = x_in + ctx_sigma * tan_at(z0, _randn(z0.shape, dev, generator))
                prev = x_in * (self.s_k[t - 1] / self.s_k[t])
                y_ins.append(x_in)
            if kv_cache:
                ctx = self.ctx_step(x_in, t, sig, cache)
            else:
                ctx = self.context(z0, torch.stack(y_ins, 1) if y_ins else None, sig)[:, -1]
            ys.append(self.sample_frame(z0, ctx, prev, t + 1, steps, guidance, generator, temp, method, power, cfg_zero_star).float())
        y = torch.stack(ys, 1)  # [B, T, N, D]
        z = self.to_sphere(z0, y, torch.arange(1, T + 1, device=dev)[None].expand(B, T))
        return (z, y) if return_tangent else z


# ============================================================================================================ self-test
def _selftest():
    """CPU float32 checks (python -m spherevideo.frameflow_ar): planner causality, KV cache == full forward, training
    rows shapes, every parameter receives a gradient (DDP without find_unused_parameters), rollout with / without the
    cache agree, outputs on the sqrt(N D) sphere."""
    from halfsphere.geometry import f
    torch.manual_seed(0)
    T, D, B = 5, 8, 2
    s_k = torch.linspace(0.05, 0.4, T)
    for patch, fsq, pred in ((1, 0, "x"), (2, 16, "v")):
        m = FrameFlowAR(s_k, token_dim=D, width=32, depth=1, heads=4, patch=patch, head_width=32, head_depth=1,
                        head_heads=4, pred=pred, ctx_fsq=fsq, grad_ckpt=True)
        for q in m.parameters():  # break adaLN-Zero / zero heads so the checks are not trivially satisfied
            nn.init.normal_(q, std=0.1)
        z0 = f(torch.randn(B, 256, D))
        y = tan_at(z0, torch.randn(B, T, 256, D))
        sig = torch.tensor([0.0, 0.2])
        m.eval()
        with torch.no_grad():
            assert m.context(z0, y[:, :T - 1], sig).shape == (B, T, 256, 32)
            # raw planner (the optional FSQ acts per token, and its rounding is discontinuous)
            cp = m.planner(z0, y[:, :T - 1], sig)
            for jf in range(1, T):  # perturb input frame jf: contexts c_0..c_{jf-1} unchanged, c_jf.. changed
                y2 = y.clone()
                y2[:, jf - 1] += 1.0
                c2 = m.planner(z0, y2[:, :T - 1], sig)
                assert (c2[:, :jf] - cp[:, :jf]).abs().max() < 1e-5, ("causality", patch, jf)
                assert (c2[:, jf:] - cp[:, jf:]).abs().max() > 1e-4, ("no effect", patch, jf)
            cache = m.planner.new_cache()
            for t in range(T):
                ct = m.planner.step(z0 if t == 0 else y[:, t - 1], t, sig, cache)
                assert (ct - cp[:, t]).abs().max() < 1e-4, ("kv cache", patch, t, float((ct - cp[:, t]).abs().max()))
            g1, g2 = torch.Generator().manual_seed(3), torch.Generator().manual_seed(3)
            za = m.sample(z0, steps=3, guidance=1.5, generator=g1, kv_cache=True, cfg_zero_star=True)
            zb = m.sample(z0, steps=3, guidance=1.5, generator=g2, kv_cache=False, cfg_zero_star=True)
            assert za.shape == (B, T, 256, D)
            if not fsq:
                assert (za - zb).abs().max() < 1e-3, ("rollout cache", float((za - zb).abs().max()))
            nrm = za.flatten(2).norm(dim=-1) / math.sqrt(256 * D)
            assert (nrm - 1).abs().max() < 1e-3, nrm
        m.train()
        H, R = T, 2
        sel = torch.arange(T)[None].expand(B, T)
        tau = torch.rand(B, R, H)
        drop = torch.rand(B, R, H) < 0.5
        o = m.train_rows(z0, y, sel, sig, tau, drop)
        assert o["yh"].shape == (B, R, H, 256, D) and o["y"].shape == (B, H, 256, D)
        assert torch.allclose(o["y"], y[:, :H])
        ((o["vh"] - o["v"]).square().mean() + o["yh"].square().mean()).backward()
        miss = [n for n, q in m.named_parameters() if q.grad is None]
        assert not miss, ("no grad", miss)
        print(f"selftest ok: patch {patch}, fsq {fsq}, pred {pred}, {sum(q.numel() for q in m.parameters())} params")


if __name__ == "__main__":
    _selftest()
