"""FrameNet-PF: per-frame image-to-video regressor in the SE2 latent space (Animal Kingdom, 2026-11-30 recipe).

Input  z0 [B, 256, 384] (SE2 encoder latent of frame 0, on the sqrt(N*D) sphere) and a frame index k in 1..T.
Output the latent of that ONE frame, with one of two output parameterisations (param):
  'tangent' (default): z^_k = exp_z0( s_k * P_z0(y^) ), y^ = net(z0, k) a unit-scale tangent (as FrameFlow: target
             y_k = log_z0(z_k) / s_k, s_k = mean angle at horizon k, P_z0 = tangent projection at z0);
  'direct' : z^_k = f(y^), the head outputs all 256 x 384 tokens (no input residual, no s_k, no exp map) and f
             spherifies them onto the sqrt(N*D) sphere (global RMS norm, halfsphere.geometry.f; as the R4 recipe).

Network (design of spherevideo/framenet.py, DiT-like): token embedding + learned positions + the frame embedding
c = MLP(sinusoid(k / T)) added to every token, then `depth` adaLN-Zero transformer blocks over the 256 tokens (qk-norm
SDPA attention, conditioning c on every block; zero-init gates), adaLN output norm (zero-init modulation) and a linear
head (head_init: 'normal' = N(0, 0.02) weights as R4 [default]; 'zero' = zero-init, so z^_k = z0 at init for
'tangent'). No dropout.
"""
import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from halfsphere.geometry import exp_map, f, tangent
from spherevideo.frameflow import Attn
from spherevideo.framenet import time_embedding


class Block(nn.Module):
    """adaLN-Zero transformer block (shift / scale / gate for attention and MLP from the frame embedding)."""

    def __init__(self, dim, heads, mlp_ratio=4.0):
        super().__init__()
        self.n1 = nn.LayerNorm(dim, elementwise_affine=False)
        self.attn = Attn(dim, heads)
        self.n2 = nn.LayerNorm(dim, elementwise_affine=False)
        self.mlp = nn.Sequential(nn.Linear(dim, int(dim * mlp_ratio)), nn.GELU(approximate="tanh"), nn.Linear(int(dim * mlp_ratio), dim))
        self.mod = nn.Linear(dim, 6 * dim)
        nn.init.zeros_(self.mod.weight)
        nn.init.zeros_(self.mod.bias)

    def forward(self, h, c):  # h [B, N, C], c [B, C]
        s1, b1, g1, s2, b2, g2 = self.mod(c)[:, None].chunk(6, dim=-1)
        h = h + g1 * self.attn(self.n1(h) * (1 + s1) + b1)
        return h + g2 * self.mlp(self.n2(h) * (1 + s2) + b2)


class FrameNetPF(nn.Module):
    def __init__(self, s_k, token_dim=384, n_tokens=256, width=768, depth=12, heads=12, mlp_ratio=4.0, grad_ckpt=False,
                 param="tangent", head_init="normal"):
        super().__init__()
        assert param in ("tangent", "direct") and head_init in ("normal", "zero")
        self.register_buffer("s_k", torch.as_tensor(s_k, dtype=torch.float32))  # [T] radians, horizon k -> s_k[k-1]
        self.T = len(s_k)
        self.param = param
        self.grad_ckpt = grad_ckpt
        self.inp = nn.Linear(token_dim, width)
        self.pos = nn.Parameter(torch.randn(1, n_tokens, width) * 0.02)
        self.temb = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width))
        self.blocks = nn.ModuleList([Block(width, heads, mlp_ratio) for _ in range(depth)])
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

    def cond(self, k):
        return self.temb(time_embedding(k.float() / self.T, self.pos.shape[-1]))

    def forward(self, z0, k):
        """z0 [B,N,D], k [B] int in 1..T -> raw head output y^ [B,N,D] float32 (tangent: unit-scale tangent estimate,
        not yet projected; direct: the frame's tokens before spherify)."""
        c = self.cond(k)
        h = self.inp(z0) + self.pos + c[:, None]
        ck = self.grad_ckpt and self.training and torch.is_grad_enabled()
        for b in self.blocks:
            h = checkpoint(b, h, c, use_reentrant=False) if ck else b(h, c)
        s, b_ = self.out_mod(c)[:, None].chunk(2, dim=-1)
        return self.out(self.out_norm(h) * (1 + s) + b_).float()

    def to_sphere(self, z0, yh, k):
        """raw head output -> z^ on the sphere (float32, no autocast)."""
        with torch.autocast(z0.device.type, enabled=False):
            if self.param == "direct":
                return f(yh.float())
            z0 = z0.float()
            tan = tangent(z0, yh.float()) * self.s_k[k - 1].view(-1, 1, 1)
            return exp_map(z0, tan)

    def predict(self, z0, k):
        return self.to_sphere(z0, self(z0, k), k)

    @torch.no_grad()
    def sample(self, z0, T=None, chunk=64):
        """All horizons 1..T for each z0 [B,N,D] -> [B,T,N,D] (one deterministic pass per frame, batched)."""
        T = T or self.T
        B = z0.shape[0]
        zr = z0[:, None].expand(B, T, *z0.shape[1:]).reshape(B * T, *z0.shape[1:])
        kr = torch.arange(1, T + 1, device=z0.device).repeat(B)
        out = []
        for i in range(0, B * T, chunk):
            with torch.autocast(z0.device.type, dtype=torch.bfloat16):
                yh = self(zr[i:i + chunk], kr[i:i + chunk])
            out.append(self.to_sphere(zr[i:i + chunk], yh, kr[i:i + chunk]))
        return torch.cat(out).view(B, T, *z0.shape[1:])
