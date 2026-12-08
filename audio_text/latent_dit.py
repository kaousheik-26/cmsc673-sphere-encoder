"""Text-conditioned flow-matching DiT over the frozen SE2 latent (256 tokens x 384 channels).

x_t = (1 - t) x0 + t eps,  model predicts v = eps - x0,  t ~ shifted logit-normal.
Conditioning: adaLN-Zero from (timestep embedding + MLP(CLAP text embedding)); a learned null text vector
replaces the caption for classifier-free guidance.
Sampling: Euler from t = 1 to 0 on the same shifted schedule, CFG on v.
x0 is the spherified SE2 latent, normalised per channel with dataset statistics (mu, sd); to decode:
z = SE2.f(x * sd + mu) -> frozen SE2 decoder at angle 0.
Usage (library, imported by train_latent.py / eval_latent.py / its_distill.py):
  from latent_dit import LatentDiT, fm_loss, sample
  loss = fm_loss(model, x0, temb, drop); x0_hat = sample(model, temb, steps=50, cfg=3.0)
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def sincos_2d(n, dim):
    """Fixed 2-D sin-cos position embedding for n tokens on a sqrt(n) x sqrt(n) grid -> [1, n, dim].

    dim/4 frequencies each for sin(x), cos(x), sin(y), cos(y); dim must be divisible by 4.
    """
    g = int(math.isqrt(n)); assert g * g == n  # 256 tokens -> 16 x 16 grid
    y, x = torch.meshgrid(torch.arange(g, dtype=torch.float32), torch.arange(g, dtype=torch.float32), indexing="ij")
    om = 1.0 / 10000 ** (torch.arange(dim // 4, dtype=torch.float32) / (dim // 4))
    out = [torch.sin(x.flatten()[:, None] * om), torch.cos(x.flatten()[:, None] * om),
           torch.sin(y.flatten()[:, None] * om), torch.cos(y.flatten()[:, None] * om)]
    return torch.cat(out, 1)[None]  # [1, n, dim]


def t_embed(t, dim=256):
    """Sinusoidal timestep embedding: t [B] in [0, 1] (scaled by 1000) -> [B, dim] (cos half, sin half)."""
    half = dim // 2
    f = torch.exp(-math.log(10000) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
    a = t.float()[:, None] * 1000 * f[None]
    return torch.cat([torch.cos(a), torch.sin(a)], -1)


class Block(nn.Module):
    """DiT block with adaLN-Zero: pre-LN (no affine) self-attention with QK RMSNorm, then a GELU MLP.

    The conditioning vector c [B, h] gives per-block shift / scale / gate for both branches; the ada linear is
    zero-initialised, so every block starts as the identity.
    """
    def __init__(self, h, heads, mlp=4.0):
        super().__init__()
        self.heads = heads
        self.n1 = nn.LayerNorm(h, elementwise_affine=False, eps=1e-6)
        self.qkv = nn.Linear(h, 3 * h)
        self.qn = nn.RMSNorm(h // heads, eps=1e-6); self.kn = nn.RMSNorm(h // heads, eps=1e-6)  # QK-norm per head
        self.proj = nn.Linear(h, h)
        self.n2 = nn.LayerNorm(h, elementwise_affine=False, eps=1e-6)
        self.mlp = nn.Sequential(nn.Linear(h, int(h * mlp)), nn.GELU(approximate="tanh"), nn.Linear(int(h * mlp), h))
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(h, 6 * h))
        nn.init.zeros_(self.ada[1].weight); nn.init.zeros_(self.ada[1].bias)  # adaLN-Zero: gates start at 0

    def forward(self, x, c):
        """x [B, N, h] tokens, c [B, h] conditioning -> [B, N, h]."""
        s1, b1, g1, s2, b2, g2 = self.ada(c)[:, None].chunk(6, -1)  # each [B, 1, h]
        B, N, H = x.shape
        y = self.n1(x) * (1 + s1) + b1
        q, k, v = self.qkv(y).view(B, N, 3, self.heads, H // self.heads).permute(2, 0, 3, 1, 4)  # each [B, heads, N, h/heads]
        y = F.scaled_dot_product_attention(self.qn(q), self.kn(k), v).transpose(1, 2).reshape(B, N, H)  # back to [B, N, H]
        x = x + g1 * self.proj(y)
        x = x + g2 * self.mlp(self.n2(x) * (1 + s2) + b2)
        return x


class LatentDiT(nn.Module):
    """Flow-matching DiT over SE2 latents [B, tokens=256, chans=384], conditioned on a CLAP text embedding.

    Conditioning c = MLP(text emb) (or the learned `null` for dropped captions) + MLP(timestep embedding),
    used for adaLN in every block and in the final layer. Output = predicted velocity v [B, tokens, chans].
    Buffers mu / sd [chans] hold the per-channel latent statistics (set by train_latent.py; saved in the state dict).
    """
    def __init__(self, tokens=256, chans=384, hidden=768, depth=16, heads=12, text_dim=512):
        super().__init__()
        self.tokens, self.chans = tokens, chans
        self.inp = nn.Linear(chans, hidden)
        self.register_buffer("pos", sincos_2d(tokens, hidden), persistent=False)  # fixed, recomputed at init (not saved)
        self.temb = nn.Sequential(nn.Linear(256, hidden), nn.SiLU(), nn.Linear(hidden, hidden))  # 256 = t_embed dim
        self.text = nn.Sequential(nn.Linear(text_dim, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        self.null = nn.Parameter(torch.zeros(hidden))  # conditioning used for dropped / unconditional text
        self.blocks = nn.ModuleList([Block(hidden, heads) for _ in range(depth)])
        self.nf = nn.LayerNorm(hidden, elementwise_affine=False, eps=1e-6)
        self.ada_f = nn.Sequential(nn.SiLU(), nn.Linear(hidden, 2 * hidden))
        self.out = nn.Linear(hidden, chans)
        for m in (self.ada_f[1], self.out):
            nn.init.zeros_(m.weight); nn.init.zeros_(m.bias)  # final adaLN and output start at zero -> v = 0 at init
        self.register_buffer("mu", torch.zeros(chans)); self.register_buffer("sd", torch.ones(chans))

    def cond(self, temb, drop=None):
        """Text conditioning: temb [B, text_dim] -> [B, hidden]; rows with drop=True (bool [B]) get `null`."""
        c = self.text(temb.float())
        if drop is not None:
            c = torch.where(drop[:, None], self.null.expand_as(c), c)
        return c

    def forward(self, x, t, c=None, temb=None, drop=None):
        """x [B, tokens, chans] noisy normalised latent, t [B] in [0, 1] -> velocity [B, tokens, chans].

        Pass either c (precomputed text conditioning [B, hidden], as in sample()) or temb (+ optional drop).
        """
        if c is None:
            c = self.cond(temb, drop)
        c = c + self.temb(t_embed(t))  # add the timestep conditioning
        h = self.inp(x) + self.pos  # [B, tokens, hidden]
        for b in self.blocks:
            h = b(h, c)
        s, b_ = self.ada_f(c)[:, None].chunk(2, -1)
        return self.out(self.nf(h) * (1 + s) + b_)

    # ---- normalisation of the SE2 latent ----
    def norm(self, z):
        """SE2 latent -> normalised DiT space (per channel: (z - mu) / sd)."""
        return (z - self.mu) / self.sd

    def denorm(self, x):
        """Normalised DiT space -> SE2 latent (x * sd + mu); apply SE2's f() before decoding."""
        return x * self.sd + self.mu


def shift_t(t, s):
    """Timestep shift t -> s t / (1 + (s - 1) t); s > 1 moves t towards 1 (more noise). Maps [0, 1] -> [0, 1]."""
    return s * t / (1 + (s - 1) * t)


def fm_loss(model, x0, temb, drop, shift=3.0):
    """Flow-matching loss for clean normalised latents x0 [B, N, C].

    t = shift_t(sigmoid(N(0, 1))) (logit-normal, shifted); x_t = (1 - t) x0 + t eps; MSE of the model's
    velocity against the target v = eps - x0. temb [B, 512] CLAP text emb, drop bool [B] (caption dropout).
    """
    B = x0.shape[0]
    t = shift_t(torch.sigmoid(torch.randn(B, device=x0.device)), shift)
    e = torch.randn_like(x0)
    xt = (1 - t[:, None, None]) * x0 + t[:, None, None] * e  # t = 0: data, t = 1: pure noise
    v = model(xt, t, temb=temb, drop=drop)
    return F.mse_loss(v.float(), (e - x0).float())


@torch.no_grad()
def sample(model, temb, steps=50, cfg=3.0, shift=3.0, noise=None):
    """temb [B, 512] CLAP text embeddings -> normalised latent [B, 256, 384].

    Euler integration of the learned velocity from t = 1 to 0 over `steps` steps on the shifted schedule;
    cfg = guidance scale on v (1.0 = no guidance, single forward). noise: optional fixed start [B, 256, 384].
    Decode with model.denorm(x), then the frozen SE2 (train_latent.Frozen.decode).
    """
    B, dev = temb.shape[0], temb.device
    x = noise if noise is not None else torch.randn(B, model.tokens, model.chans, device=dev)
    cc = model.cond(temb)
    cu = model.null.expand_as(cc)  # unconditional branch
    ts = shift_t(torch.linspace(1, 0, steps + 1, device=dev), shift)  # steps + 1 times from 1 (noise) to 0 (data)
    for i in range(steps):
        t = ts[i].expand(B)
        if cfg != 1.0:
            v = model(torch.cat([x, x]), torch.cat([t, t]), torch.cat([cc, cu]))  # cond + uncond in one batch
            vc, vu = v.chunk(2)
            v = vu + cfg * (vc - vu)  # classifier-free guidance on the velocity
        else:
            v = model(x, t, cc)
        x = x + (ts[i + 1] - ts[i]) * v.float()  # Euler step (dt < 0, moving towards data)
    return x
