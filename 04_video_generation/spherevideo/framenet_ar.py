"""FrameNet-AR: autoregressive (causal next-frame) image-to-video regressor in the SE2 latent space (Animal Kingdom).

Sibling of FrameNet-PF (spherevideo/framenet_pf.py). Every frame is represented in the tangent plane at the first
frame z0 (SE2 encoder latent [256, 384] on the sqrt(N*D) sphere), as in FrameNet-PF / FrameFlow:

    y_t = log_z0(z_t) / s_t        t = 1..T   (s_t = mean train angle at horizon t, so y_t has ~unit RMS)

Sequence: positions p = 0..L-1 (L <= T), one frame of 256 tokens each. Position 0 = z0's own tokens (projection inp0);
position p >= 1 = the context frame y_p (projection inp). The output at position p is the x-prediction of the NEXT frame
y_{p+1} (raw head output y^, not yet projected), so one pass over positions 0..T-1 predicts frames 1..T. Map back:
z^_{p+1} = exp_z0( s_{p+1} P_z0(y^) ), P_z0 = tangent projection at z0.

Backbone: factorised space-time transformer, width 768, `depth` (S, T) block pairs. S = attention over the 256 tokens
of one frame; T = attention over the frames of one token position with a CAUSAL mask (position p sees 0..p only).
Every block is adaLN-Zero (shift / scale / gate from a per-frame conditioning c_p, zero-init), qk-norm SDPA.
c_p = MLP(sinusoid(p / T)) [+ MLP(sinusoid(sigma / 0.3)) when noise_cond: the context-noise std of the window, so the
level is a knob at inference]. Learned token-position (pos_s, per token) and frame-position (pos_t, per position)
embeddings. adaLN output norm (zero-init modulation) + linear head (N(0, 0.02) weights by default, as FrameNet-PF).
Nothing else mixes across frames (LayerNorm / MLP / head are per token, c_p depends on p and sigma only), so the
output at position p is a function of the inputs at positions 0..p only (checked by `selfcheck`).

Inference: `rollout` generates frames 1..T autoregressively; the fed-back context of frame t is P_z0(y^_t) (the exact
tangent of the generated frame, since log_z0(exp_z0(s P(y^))) / s = P(y^)). With kv_cache=True each step runs one frame
through the network and the temporal blocks attend to cached keys / values (cost ~ one full pass); kv_cache=False
recomputes the whole prefix every step (reference path).
"""
import copy
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from halfsphere.geometry import exp_map, tangent
from spherevideo.framenet import time_embedding
from spherevideo.predict import log_map

SIGMA_REF = 0.3  # context-noise std that maps to sinusoid argument 1


class Attn(nn.Module):
    """qk-norm multi-head SDPA (same layout as spherevideo.frameflow.Attn) with an optional causal mask and KV cache."""

    def __init__(self, dim, heads):
        super().__init__()
        self.h = heads
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.qn = nn.RMSNorm(dim // heads)
        self.kn = nn.RMSNorm(dim // heads)

    def forward(self, x, causal=False, cache=None):
        """x [S, N, C] (S independent sequences of length N). cache: dict holding 'k', 'v' [S, H, n_prev, d] of earlier
        positions (updated in place); with a non-empty cache, x must be ONE new position (N == 1), which attends to all
        cached positions and itself (= the causal row of that position)."""
        S, N, C = x.shape
        q, k, v = self.qkv(x).view(S, N, 3, self.h, C // self.h).permute(2, 0, 3, 1, 4)  # each [S, H, N, d]
        q, k = self.qn(q), self.kn(k)
        if cache is not None and "k" in cache:
            assert N == 1, "KV cache: one new position per call"
            k = torch.cat([cache["k"], k], 2)
            v = torch.cat([cache["v"], v], 2)
            is_causal = False  # the single query is the last position: it may see every cached key
        else:
            is_causal = causal and N > 1
        if cache is not None:
            cache["k"], cache["v"] = k, v
        o = F.scaled_dot_product_attention(q, k, v, is_causal=is_causal)
        return self.proj(o.transpose(1, 2).reshape(S, N, C))


class ARBlock(nn.Module):
    """adaLN-Zero block; axis 's' = attention within a frame (over tokens), 't' = causal attention across frames."""

    def __init__(self, dim, heads, axis, mlp_ratio=4.0):
        super().__init__()
        assert axis in ("s", "t")
        self.axis = axis
        self.n1 = nn.LayerNorm(dim, elementwise_affine=False)
        self.attn = Attn(dim, heads)
        self.n2 = nn.LayerNorm(dim, elementwise_affine=False)
        self.mlp = nn.Sequential(nn.Linear(dim, int(dim * mlp_ratio)), nn.GELU(approximate="tanh"), nn.Linear(int(dim * mlp_ratio), dim))
        self.mod = nn.Linear(dim, 6 * dim)
        nn.init.zeros_(self.mod.weight)
        nn.init.zeros_(self.mod.bias)

    def forward(self, h, c, cache=None):  # h [B, L, P, C] (L frames x P tokens), c [B, L, C] per-frame conditioning
        B, L, P, C = h.shape
        s1, b1, g1, s2, b2, g2 = self.mod(c)[:, :, None].chunk(6, dim=-1)  # each [B, L, 1, C]
        x = self.n1(h) * (1 + s1) + b1
        if self.axis == "s":
            a = self.attn(x.reshape(B * L, P, C)).view(B, L, P, C)
        else:
            a = self.attn(x.transpose(1, 2).reshape(B * P, L, C), causal=True, cache=cache).view(B, P, L, C).transpose(1, 2)
        h = h + g1 * a
        return h + g2 * self.mlp(self.n2(h) * (1 + s2) + b2)


class FrameNetAR(nn.Module):
    def __init__(self, s_k, token_dim=384, n_tokens=256, width=768, depth=8, heads=12, mlp_ratio=4.0, grad_ckpt=False,
                 head_init="normal", noise_cond=True):
        super().__init__()
        assert head_init in ("normal", "zero")
        self.register_buffer("s_k", torch.as_tensor(s_k, dtype=torch.float32))  # [T] radians, frame t -> s_k[t-1]
        self.T = len(s_k)
        self.grad_ckpt = grad_ckpt
        self.width = width
        self.inp0 = nn.Linear(token_dim, width)  # frame 0: z0's own tokens
        self.inp = nn.Linear(token_dim, width)  # frames >= 1: unit-scale tangents y_t at z0
        self.pos_s = nn.Parameter(torch.randn(1, 1, n_tokens, width) * 0.02)  # token position
        self.pos_t = nn.Parameter(torch.randn(1, self.T, 1, width) * 0.02)  # frame position 0..T-1
        self.temb = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width))
        self.nemb = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width)) if noise_cond else None
        self.blocks = nn.ModuleList([ARBlock(width, heads, "st"[i % 2], mlp_ratio) for i in range(2 * depth)])
        self.out_norm = nn.LayerNorm(width, elementwise_affine=False)
        self.out_mod = nn.Linear(width, 2 * width)
        self.out = nn.Linear(width, token_dim)  # "head" (own LR group in the trainer)
        nn.init.zeros_(self.out_mod.weight)
        nn.init.zeros_(self.out_mod.bias)
        nn.init.zeros_(self.out.bias)
        if head_init == "zero":
            nn.init.zeros_(self.out.weight)
        else:
            nn.init.normal_(self.out.weight, std=0.02)

    # ------------------------------------------------------------------------------------------------ geometry helpers
    @staticmethod
    def tan(z0, y):
        """project y [B,N,D] or [B,L,N,D] onto the tangent plane at z0 [B,N,D] (float32)."""
        z0, y = z0.float(), y.float()
        if y.dim() == 3:
            return tangent(z0, y)
        B, L = y.shape[:2]
        z = z0[:, None].expand_as(y).reshape(B * L, *z0.shape[1:])
        return tangent(z, y.reshape(B * L, *z0.shape[1:])).view_as(y)

    def target(self, z0, zt):
        """real frames 1..L zt [B,L,N,D] -> unit-scale tangents y [B,L,N,D] (float32)."""
        with torch.autocast(z0.device.type, enabled=False):
            B, L = zt.shape[:2]
            z = z0.float()[:, None].expand(B, L, *z0.shape[1:]).reshape(B * L, *z0.shape[1:])
            y = log_map(z, zt.float().reshape(B * L, *z0.shape[1:])).view(B, L, *z0.shape[1:])
            return y / self.s_k[:L].view(1, L, 1, 1)

    def to_sphere(self, z0, yh):
        """raw head outputs yh [B,L,N,D] for frames 1..L -> z^ [B,L,N,D] on the sphere (float32, no autocast)."""
        with torch.autocast(z0.device.type, enabled=False):
            B, L = yh.shape[:2]
            t = self.tan(z0, yh) * self.s_k[:L].view(1, L, 1, 1)
            z = z0.float()[:, None].expand(B, L, *z0.shape[1:]).reshape(B * L, *z0.shape[1:])
            return exp_map(z, t.reshape(B * L, *z0.shape[1:])).view(B, L, *z0.shape[1:])

    # ------------------------------------------------------------------------------------------------ network
    def cond(self, pos, sigma, B):
        """pos [L] long frame positions, sigma [B] context-noise std (or None = 0) -> c [B, L, C]."""
        c = self.temb(time_embedding(pos.float() / self.T, self.width))[None].expand(B, -1, -1)
        if self.nemb is not None:
            if sigma is None:
                sigma = torch.zeros(B, device=pos.device)
            c = c + self.nemb(time_embedding(sigma.float() / SIGMA_REF, self.width))[:, None]
        return c

    def head(self, h, c):
        s, b_ = self.out_mod(c)[:, :, None].chunk(2, dim=-1)
        return self.out(self.out_norm(h) * (1 + s) + b_).float()

    def forward(self, z0, yin=None, sigma=None):
        """Teacher-forced pass. z0 [B,N,D]; yin [B,L-1,N,D] context tangents of frames 1..L-1 (None / empty = L 1);
        sigma [B] context-noise std (conditioning only). Returns raw next-frame predictions y^ [B,L,N,D] float32:
        row p = prediction of frame p+1 from positions 0..p."""
        B = z0.shape[0]
        h = self.inp0(z0)[:, None]
        if yin is not None and yin.shape[1] > 0:
            h = torch.cat([h, self.inp(yin).to(h.dtype)], 1)
        L = h.shape[1]
        assert L <= self.T, (L, self.T)
        h = h + self.pos_s + self.pos_t[:, :L]
        c = self.cond(torch.arange(L, device=z0.device), sigma, B)
        ck = self.grad_ckpt and self.training and torch.is_grad_enabled()
        for b in self.blocks:
            h = checkpoint(b, h, c, use_reentrant=False) if ck else b(h, c)
        return self.head(h, c)

    def step(self, z0, x, t, sigma, caches):
        """One KV-cached position. x [B,N,D] = context tangent of frame t (ignored for t = 0, which uses z0); caches = one
        dict per block (only temporal blocks use theirs), holding positions 0..t-1. Returns y^ of frame t+1 [B,N,D]."""
        B = z0.shape[0]
        h = (self.inp0(z0) if t == 0 else self.inp(x))[:, None]  # [B, 1, N, C]
        h = h + self.pos_s + self.pos_t[:, t:t + 1]
        c = self.cond(torch.full((1,), t, device=z0.device, dtype=torch.long), sigma, B)
        for b, cache in zip(self.blocks, caches):
            h = b(h, c, cache if b.axis == "t" else None)
        return self.head(h, c)[:, 0]

    # ------------------------------------------------------------------------------------------------ inference
    @torch.no_grad()
    def rollout(self, z0, T=None, sigma=0.0, kv_cache=True, teacher=None, generator=None, amp=True, return_tangent=False,
                return_raw=False):
        """Autoregressive generation of frames 1..T from z0 [B,N,D] -> z^ [B,T,N,D] on the sphere (float32).
        sigma: context-noise level fed as conditioning; if > 0 the fed-back frames also get that much Gaussian tangent
        noise (0 = clean, default). teacher [B,>=T-1,N,D]: feed these context tangents instead of the model's own
        predictions (cache-equivalence check). return_tangent: also P_z0(y^) [B,T,N,D] (unit scale).
        return_raw: return the raw head outputs y^ [B,T,N,D] only."""
        T = T or self.T
        B, dev = z0.shape[0], z0.device
        z0 = z0.float()
        sig = torch.full((B,), float(sigma), device=dev)
        caches = [dict() for _ in self.blocks] if kv_cache else None
        ctx, outs = [], []
        for t in range(T):
            if t > 0:
                if teacher is not None:
                    nxt = teacher[:, t - 1].float()
                else:
                    nxt = self.tan(z0, outs[-1])
                    if sigma > 0:
                        e = torch.randn(nxt.shape, device=dev, generator=generator)
                        nxt = nxt + float(sigma) * self.tan(z0, e)
                ctx.append(nxt)
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp):
                if kv_cache:
                    yh = self.step(z0, ctx[-1] if t > 0 else None, t, sig, caches)
                else:
                    yh = self(z0, torch.stack(ctx, 1) if ctx else None, sig)[:, -1]
            outs.append(yh.float())
        yh = torch.stack(outs, 1)
        if return_raw:
            return yh
        zh = self.to_sphere(z0, yh)
        return (zh, self.tan(z0, yh)) if return_tangent else zh

    @torch.no_grad()
    def sample(self, z0, T=None, chunk=None, **kw):
        """FrameNetPF.sample-compatible: all frames 1..T of each z0 [B,N,D] -> [B,T,N,D] (autoregressive rollout)."""
        return self.rollout(z0, T, **kw)

    # ------------------------------------------------------------------------------------------------ checks
    @torch.no_grad()
    def selfcheck(self, B=2, L=None, seed=0):
        """Causality + KV-cache equivalence on a copy of this net with its zero-init modulations randomised (else the
        blocks are the identity at init and the check is vacuous). fp32, TF32 off. Returns a dict of max errors;
        raises AssertionError on failure."""
        dev = self.s_k.device
        L = L or self.T
        m = copy.deepcopy(self).float().eval()
        g = torch.Generator(device="cpu").manual_seed(seed)
        for n, q in m.named_parameters():
            if n.endswith(("mod.weight", "mod.bias")) or (n.startswith("out.") and not q.abs().any()):
                q.copy_(torch.randn(q.shape, generator=g) * 0.02)
        N, D = m.pos_s.shape[2], m.inp.in_features
        rn = lambda *s: torch.randn(*s, generator=g).to(dev)
        z0 = rn(B, N, D)
        z0 = z0 * math.sqrt(N * D) / z0.flatten(1).norm(dim=1).view(B, 1, 1)
        yin = m.tan(z0, rn(B, L - 1, N, D))
        sig = torch.rand(B, generator=g).to(dev) * SIGMA_REF
        tf = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
        try:
            with torch.autocast(dev.type, enabled=False):
                a = m(z0, yin, sig)
                t0 = L // 2
                y2 = yin.clone()
                y2[:, t0 - 1:] += rn(B, L - t0, N, D)  # perturb the inputs at positions t0..L-1 (context frames t0..L-1)
                b = m(z0, y2, sig)
                scale = a.abs().max().clamp_min(1e-6)
                r = {"causal_leak": float((a[:, :t0] - b[:, :t0]).abs().max() / scale),
                     "future_effect": float((a[:, t0:] - b[:, t0:]).abs().max() / scale)}
                sig0 = float(sig[0])
            # cached / recomputed step-by-step passes with the same (teacher) inputs and sigma
            for name, kv in (("kv_cache_err", True), ("recompute_err", False)):
                outs = []
                for i in range(B):  # rollout takes one scalar sigma: run row by row
                    outs.append(m.rollout(z0[i:i + 1], L, sigma=float(sig[i]), kv_cache=kv, teacher=yin[i:i + 1], amp=False,
                                          return_raw=True))
                r[name] = float((torch.cat(outs) - a).abs().max() / scale)
        finally:
            torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = tf
        del m
        assert r["causal_leak"] < 1e-4, f"temporal attention leaks the future: {r}"
        assert r["future_effect"] > 1e-3, f"perturbed inputs had no effect (check is vacuous): {r} (sigma0 {sig0})"
        assert r["kv_cache_err"] < 1e-3 and r["recompute_err"] < 1e-3, f"step-by-step rollout != teacher-forced pass: {r}"
        return r


if __name__ == "__main__":  # quick CPU/GPU check with a small net: python -m spherevideo.framenet_ar
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    s = torch.linspace(0.02, 0.3, 8)
    net = FrameNetAR(s, width=128, depth=2, heads=4).to(dev)
    print("params", sum(q.numel() for q in net.parameters()))
    print(net.selfcheck())
    zz = torch.randn(2, 256, 384, device=dev)
    zz = zz * math.sqrt(256 * 384) / zz.flatten(1).norm(dim=1).view(2, 1, 1)
    print("rollout", tuple(net.rollout(zz, amp=dev == "cuda").shape))
