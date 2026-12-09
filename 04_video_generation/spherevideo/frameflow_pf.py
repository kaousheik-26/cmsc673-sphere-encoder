"""FrameFlow-PF: per-frame flow-matching image-to-video in the SE2 latent space (Animal Kingdom).

The generative counterpart of FrameNet-PF (spherevideo/framenet_pf.py): frame k is GENERATED from (z0, k) by flow
matching from pure noise, one frame per row, in the tangent plane at z0.

  target   y = log_z0(z_k) / s_k                 unit-scale tangent (s_k = mean angle at horizon k, as FrameNet-PF)
  source   x0 = sigma * P_z0(eps), eps ~ N(0, I)  per-element std ~sigma (~ y's ~1), independent per frame, no offset
  path     x_tau = (1 - tau) x0 + tau y           tau = 0 noise, tau = 1 data
  net      y^ = net(z0, x_tau, k, tau)            X-PREDICTION (clean tangent frame); velocity v^ = (y^ - x_tau) / (1 - tau)
  sample   Heun from tau = 0 to 1 on a front-loaded grid, classifier-free guidance on z0, then z^_k = exp_z0(s_k P(y))

Network (FrameNetPF backbone, DiT-B-like): the 256 z0 tokens and the 256 x_tau tokens are embedded by two linear
layers, each gets the shared learned positions + its own learned type embedding, and the two sets are concatenated
along the token axis (512 tokens). Conditioning c = MLP_k(sinusoid(k / T)) + MLP_tau(sinusoid(tau)) is added to every
token and drives adaLN-Zero in every block and the output norm. The head reads the x_tau token positions only.
Classifier-free guidance: the z0 tokens (after the input projection, before positions / type) are replaced by a
learned null (`null_z`) for the rows in `drop`. torch.where is applied whenever a `drop` mask is passed (the trainer
always passes one), so `null_z` is in the graph at every step (DDP-safe without find_unused_parameters).
"""
import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from halfsphere.geometry import exp_map, tangent
from spherevideo.framenet import time_embedding
from spherevideo.framenet_pf import Block


def tau_grid(steps, power=2.0):
    """tau_i = (i / steps)^power, i = 0..steps (power > 1: small steps near tau = 0, where the sample commits)."""
    return [(i / steps) ** power for i in range(steps + 1)]


class FrameFlowPF(nn.Module):
    def __init__(self, s_k, token_dim=384, n_tokens=256, width=768, depth=12, heads=12, mlp_ratio=4.0, grad_ckpt=False,
                 head_init="normal"):
        super().__init__()
        assert head_init in ("normal", "zero")
        self.register_buffer("s_k", torch.as_tensor(s_k, dtype=torch.float32))  # [T] radians, horizon k -> s_k[k-1]
        self.T = len(s_k)
        self.n_tokens = n_tokens
        self.grad_ckpt = grad_ckpt
        self.inp_z = nn.Linear(token_dim, width)  # conditioning frame z0
        self.inp_x = nn.Linear(token_dim, width)  # noisy tangent frame x_tau
        self.null_z = nn.Parameter(torch.zeros(1, n_tokens, width))  # CFG null (replaces inp_z(z0))
        self.pos = nn.Parameter(torch.randn(1, n_tokens, width) * 0.02)  # shared spatial positions
        self.type_emb = nn.Parameter(torch.randn(2, width) * 0.02)  # [0] = z0 tokens, [1] = x_tau tokens
        self.kemb = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width))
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

    def cond(self, k, tau):
        w = self.pos.shape[-1]
        return self.kemb(time_embedding(k.float() / self.T, w)) + self.temb(time_embedding(tau.float(), w))

    def forward(self, z0, x, k, tau, drop=None):
        """z0 [R,N,D] conditioning latent, x [R,N,D] noisy tangent frame, k [R] int in 1..T, tau [R] in [0,1],
        drop [R] bool (True = null condition) or None -> raw head output y^ [R,N,D] float32 (clean unit-scale tangent
        estimate, not yet projected onto the tangent at z0)."""
        R = z0.shape[0]
        c = self.cond(k, tau)
        hz = self.inp_z(z0)
        if drop is not None:
            hz = torch.where(drop.view(R, 1, 1), self.null_z.to(hz.dtype), hz)
        hz = hz + self.pos + self.type_emb[0]
        hx = self.inp_x(x) + self.pos + self.type_emb[1]
        h = torch.cat([hz, hx], dim=1) + c[:, None]
        ck = self.grad_ckpt and self.training and torch.is_grad_enabled()
        for b in self.blocks:
            h = checkpoint(b, h, c, use_reentrant=False) if ck else b(h, c)
        h = h[:, self.n_tokens:]
        s, b_ = self.out_mod(c)[:, None].chunk(2, dim=-1)
        return self.out(self.out_norm(h) * (1 + s) + b_).float()

    # ------------------------------------------------------------------------------------------------ geometry
    def to_sphere(self, z0, x, k):
        """unit-scale tangent estimate x (any of y^ / sampled y) -> z^ = exp_z0(s_k P_z0(x)) on the sphere (fp32)."""
        with torch.autocast(z0.device.type, enabled=False):
            z0 = z0.float()
            return exp_map(z0, tangent(z0, x.float()) * self.s_k[k - 1].view(-1, 1, 1))

    @staticmethod
    def noise(z0, sigma=1.0, generator=None):
        """x0 = sigma * P_z0(eps), eps ~ N(0, I) [R,N,D] fp32 (one generator for all rows)."""
        e = torch.randn(z0.shape, device=z0.device, generator=generator)
        return sigma * tangent(z0.float(), e)

    # ------------------------------------------------------------------------------------------------ sampling
    def xpred(self, z0, x, k, t, guidance=1.0):
        """guided x-prediction P_z0(y_u + g (y_c - y_u)) at a scalar time t (fp32). CFG on the x-prediction equals CFG
        on the velocity (v is affine in y^ with the same x and tau). guidance == 1: conditional pass only."""
        R, dev = z0.shape[0], z0.device
        tau = torch.full((R,), float(t), device=dev)
        no = torch.zeros(R, dtype=torch.bool, device=dev)
        with torch.autocast(dev.type, dtype=torch.bfloat16):
            if guidance == 1.0:
                yh = self(z0, x, k, tau, no)
            else:
                yh = self(torch.cat([z0, z0]), torch.cat([x, x]), torch.cat([k, k]), torch.cat([tau, tau]), torch.cat([no, ~no]))
        yh = yh.float()
        if guidance != 1.0:
            yc, yu = yh[:R], yh[R:]
            yh = yu + guidance * (yc - yu)
        return tangent(z0, yh)

    @torch.no_grad()
    def sample_tangent(self, z0, k, x0, steps=50, guidance=1.5, grid_power=2.0, method="heun", clamp=1e-4):
        """Integrate the flow from x0 (tau = 0) to tau = 1 for rows z0 [R,N,D], k [R], x0 [R,N,D] (tangent at z0)
        -> unit-scale tangent sample [R,N,D] fp32. Heun (2nd order) on every interval but the last, which is one Euler
        step that lands exactly on the x-prediction. clamp: floor on (1 - tau) in v = (y^ - x) / (1 - tau) (only hit if
        the last grid interval is shorter than clamp)."""
        z0 = z0.float()
        x = tangent(z0, x0.float())
        ts = tau_grid(steps, grid_power)
        for i in range(steps):
            t0, t1 = ts[i], ts[i + 1]
            dt = t1 - t0
            v1 = (self.xpred(z0, x, k, t0, guidance) - x) / max(1.0 - t0, clamp)
            xe = x + dt * v1
            if method == "heun" and i < steps - 1:
                v2 = (self.xpred(z0, xe, k, t1, guidance) - xe) / max(1.0 - t1, clamp)
                x = x + 0.5 * dt * (v1 + v2)
            else:
                x = xe
            x = tangent(z0, x)
        return x

    @torch.no_grad()
    def sample(self, z0, k, x0, chunk=256, **kw):
        """rows z0 [R,N,D], k [R], x0 [R,N,D] -> (z^ on the sphere [R,N,D], tangent sample [R,N,D]); chunked over rows."""
        zs, ys = [], []
        for i in range(0, z0.shape[0], chunk):
            y = self.sample_tangent(z0[i:i + chunk], k[i:i + chunk], x0[i:i + chunk], **kw)
            zs.append(self.to_sphere(z0[i:i + chunk], y, k[i:i + chunk]))
            ys.append(y)
        return torch.cat(zs), torch.cat(ys)
