"""FrameFlow-Joint: image-to-video by flow matching ON THE SPHERE, all frames generated jointly (SE2 latent space).

A clip is F = 1 + T latent frames [N=256 tokens, D=384], each on the sphere of radius sqrt(N*D) (unit RMS, halfsphere f).
Frame 0 (the given image) is clean and never noised; frames 1..T are generated together.

  noise      e_i  = rho * s + sqrt(1 - rho^2) * u_i      s shared by the clip, u_i per frame (corr between frames rho^2),
                    then per frame: made orthogonal to z_i and rescaled to radius sqrt(N*D)
  path       z_a  = cos(a) z + sin(a) e                  a in [0, pi/2] (0 = clean, 90 deg = noise), one a per clip;
                    every z_a stays on the sphere (rotation noising, as SE2's own noising)
  net        z^   = net(z_a, a, z0)                      X-PREDICTION of the clean frames 1..T
  loss       || z^ - z ||^2 over frames 1..T              (flow loss only)
  sample     DDIM on the sphere from a = 90 deg to 0: z^ = f(net), e^ = f(orth(z_a - cos(a) z^, z^)),
             z_a' = cos(a') z^ + sin(a') e^; classifier-free guidance on z0 (null token replaces frame 0 everywhere).

Network: factorised space-time transformer (STBlock: attention within a frame, then across the F frames of a token
position), adaLN conditioning c = MLP(angle) + MLP(pool(frame 0)); frame 0 enters through its own input projection,
noisy frames through another; learned token and frame-slot embeddings. For guidance, frame 0 is replaced by a learned
null token in BOTH paths (its input tokens and the pooled global conditioning).
"""
import math

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from spherevideo.frameflow import STBlock
from spherevideo.framenet import time_embedding


def sph(z, eps=1e-6):
    """per-frame projection onto the radius-sqrt(N*D) sphere: z [..., N, D] (unit RMS over the last two dims), fp32."""
    z = z.float()
    return z * torch.rsqrt(z.square().mean(dim=(-2, -1), keepdim=True) + eps)


def orth(v, z):
    """component of v orthogonal to z, per frame ([..., N, D])."""
    v, z = v.float(), z.float()
    return v - (v * z).sum(dim=(-2, -1), keepdim=True) / (z * z).sum(dim=(-2, -1), keepdim=True) * z


def sphere_noise(z, rho, generator=None):
    """z [B,T,N,D] clean frames -> e [B,T,N,D]: correlated Gaussian noise (shared + own), per frame orthogonal to z and on
    the sphere."""
    B, T = z.shape[:2]
    s = torch.randn((B, 1, *z.shape[2:]), device=z.device, generator=generator)
    u = torch.randn(z.shape, device=z.device, generator=generator)
    return sph(orth(rho * s + math.sqrt(max(0.0, 1 - rho * rho)) * u, z))


def rotate(z, e, a):
    """z_a = cos(a) z + sin(a) e, a [B] radians (broadcast over frames)."""
    a = a.float().view(-1, *([1] * (z.ndim - 1)))
    return torch.cos(a) * z.float() + torch.sin(a) * e.float()


def sample_angle(n, device, shift=0.55, scale=1.0, generator=None):
    """training angles a in (0, pi/2): logit-normal u = sigmoid(N(shift, scale)), a = u * pi/2. shift 0.55 -> median 57 deg
    (high noise sampled more often: coarse motion is decided there)."""
    u = torch.sigmoid(torch.randn(n, device=device, generator=generator) * scale + shift)
    return u * (math.pi / 2)


class FrameFlowJoint(nn.Module):
    def __init__(self, T=16, token_dim=384, n_tokens=256, width=768, depth=8, heads=12, mlp_ratio=4.0, grad_ckpt=False,
                 head_init="normal"):
        super().__init__()
        self.T, self.N, self.F = T, n_tokens, T + 1
        self.grad_ckpt = grad_ckpt
        self.inp_c = nn.Linear(token_dim, width)  # frame 0 (clean)
        self.inp_x = nn.Linear(token_dim, width)  # noisy frames 1..T
        self.null_c = nn.Parameter(torch.zeros(1, 1, n_tokens, width))  # CFG null for frame-0 tokens
        self.null_g = nn.Parameter(torch.zeros(1, width))  # CFG null for the pooled frame-0 conditioning
        self.pos_s = nn.Parameter(torch.randn(1, 1, n_tokens, width) * 0.02)
        self.pos_t = nn.Parameter(torch.randn(1, self.F, 1, width) * 0.02)
        self.aemb = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width))
        self.gemb = nn.Sequential(nn.Linear(token_dim, width), nn.SiLU(), nn.Linear(width, width))
        self.blocks = nn.ModuleList([STBlock(width, heads, "st"[i % 2], mlp_ratio) for i in range(2 * depth)])
        self.out_norm = nn.LayerNorm(width, elementwise_affine=False)
        self.out_mod = nn.Linear(width, 2 * width)
        self.out = nn.Linear(width, token_dim)
        nn.init.zeros_(self.out_mod.weight)
        nn.init.zeros_(self.out_mod.bias)
        nn.init.zeros_(self.out.bias)
        if head_init == "zero":
            nn.init.zeros_(self.out.weight)
        else:
            nn.init.normal_(self.out.weight, std=0.02)

    def forward(self, z0, za, a, drop=None):
        """z0 [B,N,D] clean frame 0, za [B,T,N,D] noisy frames, a [B] angle (rad), drop [B] bool (True = null frame 0)
        -> raw clean estimate of frames 1..T [B,T,N,D] fp32 (not yet projected onto the sphere)."""
        B = za.shape[0]
        hc = self.inp_c(z0)[:, None]  # [B,1,N,W]
        g = self.gemb(z0.mean(dim=1))  # [B,W] pooled frame 0
        if drop is not None:
            dm = drop.view(B, 1, 1, 1)
            hc = torch.where(dm, self.null_c.to(hc.dtype).expand_as(hc), hc)
            g = torch.where(drop.view(B, 1), self.null_g.to(g.dtype).expand_as(g), g)
        h = torch.cat([hc, self.inp_x(za)], dim=1) + self.pos_s + self.pos_t
        c = self.aemb(time_embedding(a / (math.pi / 2), h.shape[-1])) + g
        ck = self.grad_ckpt and self.training and torch.is_grad_enabled()
        for b in self.blocks:
            h = checkpoint(b, h, c, use_reentrant=False) if ck else b(h, c)
        s, b_ = self.out_mod(c)[:, None, None].chunk(2, dim=-1)
        return self.out(self.out_norm(h[:, 1:]) * (1 + s) + b_).float()

    def predict(self, z0, za, a, guidance=1.0):
        """clean estimate on the sphere with classifier-free guidance on frame 0."""
        if guidance == 1.0:
            return sph(self(z0, za, a))
        B = za.shape[0]
        drop = torch.cat([torch.zeros(B, dtype=torch.bool, device=za.device), torch.ones(B, dtype=torch.bool, device=za.device)])
        out = self(torch.cat([z0, z0]), torch.cat([za, za]), torch.cat([a, a]), drop)
        cnd, unc = out[:B], out[B:]
        return sph(unc + guidance * (cnd - unc))

    @torch.no_grad()
    def sample(self, z0, steps=30, guidance=1.0, rho=0.7, generator=None, a_power=1.0, return_traj=False):
        """z0 [B,N,D] -> generated frames 1..T [B,T,N,D] on the sphere (fp32). Angle grid 90 deg -> 0, a_i = 90 (1-i/S)^p."""
        B = z0.shape[0]
        shp = (B, self.T, *z0.shape[1:])
        s = torch.randn((B, 1, *z0.shape[1:]), device=z0.device, generator=generator)
        u = torch.randn(shp, device=z0.device, generator=generator)
        za = sph(rho * s + math.sqrt(max(0.0, 1 - rho * rho)) * u)  # a = 90 deg: a point on the sphere
        grid = [(math.pi / 2) * (1 - i / steps) ** a_power for i in range(steps + 1)]
        traj = []
        zh = za
        for i in range(steps):
            a, a2 = grid[i], grid[i + 1]
            av = torch.full((B,), a, device=z0.device)
            zh = self.predict(z0, za, av, guidance)
            if a2 <= 0:
                za = zh
                break
            eh = sph(orth(za - math.cos(a) * zh, zh))  # implied noise direction, orthogonal to z^, on the sphere
            za = math.cos(a2) * zh + math.sin(a2) * eh
            if return_traj:
                traj.append(zh)
        return (sph(za), traj) if return_traj else sph(za)
