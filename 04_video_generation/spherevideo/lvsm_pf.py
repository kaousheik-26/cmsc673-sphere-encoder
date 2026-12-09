"""LVSM-PF: per-frame image-to-video in the SE2 latent space on an LVSM decoder-only body (Animal Kingdom).

Same task and interface as FrameNet-PF (spherevideo/framenet_pf.py): frame 0 and a frame index k in 1..T -> the SE2
latent of frame k, one frame per row. The body is the R4 / LVSM scene decoder-only transformer (dev-vinayak
se3d/routes/r4_lvsm/model.py: 24 pre-norm blocks, width 768, head dim 64, QK-RMSNorm, 8 px patches), with the same
parameter names, so an R4 `model_last.pt` loads directly (load_r4). Changes for video:

  input view   frame 0 as an image (RGB in [0, 1]) + the Plucker rays of one fixed canonical camera (identity pose,
               60 deg field of view); one input view (R4 used two posed views)
  target query the same canonical rays through `target_pose_tokenizer` (a static camera) + a learned per-frame
               embedding `k_embed[k]` added to every target token. k_embed is zero-initialised, so at init the model
               is R4 asked to re-render the input view (a "freeze" start); the embedding learns the motion
  output       R4's latent head (each 2x2 group of the 32 x 32 target tokens -> one of the 16 x 16 SE2 tokens), then
               spherified (param 'direct': z^_k = f(y^), global RMS norm onto the sqrt(N*D) sphere)

R4's frozen LVSM pixel head is not kept (it only reported the original LVSM render).
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat
from einops.layers.torch import Rearrange
from torch.utils.checkpoint import checkpoint

from halfsphere.geometry import f


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)).type_as(x) * self.weight.type_as(x)


class Attention(nn.Module):
    def __init__(self, dim, head_dim):
        super().__init__()
        self.head_dim = head_dim
        self.to_qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.fc = nn.Linear(dim, dim, bias=False)
        self.q_norm, self.k_norm = RMSNorm(head_dim), RMSNorm(head_dim)

    def forward(self, x):
        q, k, v = (rearrange(t, "b l (h d) -> b h l d", d=self.head_dim) for t in self.to_qkv(x).chunk(3, -1))
        q, k = self.q_norm(q), self.k_norm(k)
        return self.fc(rearrange(F.scaled_dot_product_attention(q, k, v), "b h l d -> b l (h d)"))


class MLP(nn.Module):
    def __init__(self, dim, ratio=4):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(dim, dim * ratio, bias=False), nn.GELU(), nn.Linear(dim * ratio, dim, bias=False), nn.Dropout(0.0))

    def forward(self, x):
        return self.mlp(x)


class Block(nn.Module):
    def __init__(self, dim, head_dim):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(dim, bias=False), nn.LayerNorm(dim, bias=False)
        self.attn, self.mlp = Attention(dim, head_dim), MLP(dim)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


def _shared_block(blk, x_in, x_t, K):
    """One R4 Block with the input tokens x_in [B,n,d] shared by K target sequences x_t [B*K,n,d] (window-major).
    Same parameters as Block.forward; input tokens attend to themselves, target tokens to [input ; own]."""
    a, hd = blk.attn, blk.attn.head_dim

    def qkv(x):
        q, k, v = (rearrange(t, "b l (h d) -> b h l d", d=hd) for t in a.to_qkv(x).chunk(3, -1))
        return a.q_norm(q), a.k_norm(k), v

    qi, ki, vi = qkv(blk.norm1(x_in))
    qt, kt, vt = qkv(blk.norm1(x_t))
    oi = F.scaled_dot_product_attention(qi, ki, vi)
    ot = F.scaled_dot_product_attention(qt, torch.cat([ki.repeat_interleave(K, 0), kt], 2), torch.cat([vi.repeat_interleave(K, 0), vt], 2))
    x_in = x_in + a.fc(rearrange(oi, "b h l d -> b l (h d)"))
    x_t = x_t + a.fc(rearrange(ot, "b h l d -> b l (h d)"))
    return x_in + blk.mlp(blk.norm2(x_in)), x_t + blk.mlp(blk.norm2(x_t))


def _tokenizer(in_ch, patch, d):
    return nn.Sequential(Rearrange("b c (hh ph) (ww pw) -> b (hh ww) (ph pw c)", ph=patch, pw=patch),
                         nn.Linear(in_ch * patch * patch, d, bias=False))


def canonical_rays(size=256, fov_deg=60.0):
    """Plucker rays [o x d, d] -> [6, size, size] of a camera at the origin looking down +z (OpenCV), as R4's plucker()."""
    fx = size / (2 * math.tan(math.radians(fov_deg) / 2))
    y, x = torch.meshgrid(torch.arange(size, dtype=torch.float32), torch.arange(size, dtype=torch.float32), indexing="ij")
    d = F.normalize(torch.stack([(x + 0.5 - size / 2) / fx, (y + 0.5 - size / 2) / fx, torch.ones(size, size)], -1), dim=-1)
    o = torch.zeros_like(d)
    return torch.cat([torch.cross(o, d, dim=-1), d], -1).permute(2, 0, 1).contiguous()


class LVSMPF(nn.Module):
    def __init__(self, s_k, d=768, head_dim=64, n_layer=24, patch=8, image_size=256, token_dim=384, grid=16,
                 fov_deg=60.0, grad_ckpt=False, shared=False):
        super().__init__()
        self.register_buffer("s_k", torch.as_tensor(s_k, dtype=torch.float32))  # [T] radians (losses / metrics only)
        self.T = len(s_k)
        self.param = "direct"
        self.grad_ckpt = grad_ckpt
        self.shared = shared  # trainer / sample use forward_group (frame-0 tokens shared across the frames of a window)
        self.patch, self.image_size, self.grid = patch, image_size, grid
        self.r = image_size // patch // grid  # target tokens per latent token, per side (2)
        self.image_tokenizer = _tokenizer(9, patch, d)
        self.target_pose_tokenizer = _tokenizer(6, patch, d)
        self.transformer_blocks = nn.ModuleList([Block(d, head_dim) for _ in range(n_layer)])
        self.transformer_input_layernorm = nn.LayerNorm(d, bias=False)
        self.latent_head = nn.Sequential(nn.LayerNorm(d * self.r * self.r, bias=False), nn.Linear(d * self.r * self.r, token_dim))
        self.k_embed = nn.Embedding(self.T + 1, d)
        self.register_buffer("rays", canonical_rays(image_size, fov_deg), persistent=False)
        for m in self.modules():  # LVSM init (overwritten by load_r4)
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        nn.init.zeros_(self.k_embed.weight)

    def forward(self, z0, k, img0):
        """z0 [B,N,D] (unused by the body; kept for the FrameNet-PF interface), k [B] in 1..T, img0 [B,3,H,W] in
        [0,1] -> raw head output y^ [B,N,D] float32 (the frame's tokens before spherify)."""
        B = img0.shape[0]
        rays = self.rays.to(img0.dtype)
        x_in = self.image_tokenizer(torch.cat([img0 * 2 - 1, rays.expand(B, -1, -1, -1)], 1))  # [B, n, d]
        n = x_in.shape[1]
        x_t = self.target_pose_tokenizer(rays[None]).expand(B, -1, -1) + self.k_embed(k)[:, None]
        x = self.transformer_input_layernorm(torch.cat([x_in, x_t], 1))
        ck = self.grad_ckpt and self.training and torch.is_grad_enabled()
        for blk in self.transformer_blocks:
            x = checkpoint(blk, x, use_reentrant=False) if ck else blk(x)
        g = self.image_size // self.patch
        t = rearrange(x[:, n:], "b (h r1 w r2) d -> b (h w) (r1 r2 d)", h=g // self.r, r1=self.r, w=g // self.r, r2=self.r)
        return self.latent_head(t).float()

    def forward_group(self, img0, ks):
        """Shared input view: img0 [B,3,H,W] in [0,1], ks [B,K] -> y^ [B*K,N,D] (window-major, as the trainer's rows).
        The frame-0 tokens are computed ONCE per window (self-attention among themselves only); each target frame's
        tokens attend to [frame-0 tokens ; its own tokens], as in R4. Differs from forward() only in that the input
        tokens no longer attend to the target tokens, which lets them be shared across the K frames: about
        (1 + K) / (2K) of the linear FLOPs and (1 + 2K) / (4K) of the attention FLOPs of K separate sequences."""
        B, K = ks.shape
        rays = self.rays.to(img0.dtype)
        x_in = self.image_tokenizer(torch.cat([img0 * 2 - 1, rays.expand(B, -1, -1, -1)], 1))  # [B, n, d]
        x_t = self.target_pose_tokenizer(rays[None]) + self.k_embed(ks.reshape(-1))[:, None]  # [B*K, n, d]
        x_in, x_t = self.transformer_input_layernorm(x_in), self.transformer_input_layernorm(x_t)
        ck = self.grad_ckpt and self.training and torch.is_grad_enabled()
        for blk in self.transformer_blocks:
            x_in, x_t = checkpoint(_shared_block, blk, x_in, x_t, K, use_reentrant=False) if ck else _shared_block(blk, x_in, x_t, K)
        g = self.image_size // self.patch
        t = rearrange(x_t, "b (h r1 w r2) d -> b (h w) (r1 r2 d)", h=g // self.r, r1=self.r, w=g // self.r, r2=self.r)
        return self.latent_head(t).float()

    def to_sphere(self, z0, yh, k):
        with torch.autocast(yh.device.type, enabled=False):
            return f(yh.float())

    def predict(self, z0, k, img0):
        return self.to_sphere(z0, self(z0, k, img0), k)

    @torch.no_grad()
    def sample(self, z0, img0, T=None, chunk=16):
        """All horizons 1..T for each (z0 [B,N,D], img0 [B,3,H,W] in [0,1]) -> [B,T,N,D]."""
        T = T or self.T
        B = z0.shape[0]
        zr = z0[:, None].expand(B, T, *z0.shape[1:]).reshape(B * T, *z0.shape[1:])
        ir = img0[:, None].expand(B, T, *img0.shape[1:]).reshape(B * T, *img0.shape[1:])
        kr = torch.arange(1, T + 1, device=z0.device).repeat(B)
        out = []
        if self.shared:  # one window at a time, all T frames sharing its frame-0 tokens
            for b in range(B):
                with torch.autocast(z0.device.type, dtype=torch.bfloat16):
                    yh = self.forward_group(img0[b:b + 1], kr[b * T:(b + 1) * T].view(1, T))
                out.append(self.to_sphere(None, yh, None))
            return torch.cat(out).view(B, T, *z0.shape[1:])
        for i in range(0, B * T, chunk):
            with torch.autocast(z0.device.type, dtype=torch.bfloat16):
                yh = self(zr[i:i + chunk], kr[i:i + chunk], ir[i:i + chunk])
            out.append(self.to_sphere(zr[i:i + chunk], yh, kr[i:i + chunk]))
        return torch.cat(out).view(B, T, *z0.shape[1:])


def load_r4(net, path):
    """Load an R4 run's model_last.pt (LVSMSphere state dict) into LVSMPF. Only k_embed may stay untrained; R4's
    pixel_head is dropped. A bare state dict or {'net': ...} / {'model': ...} are accepted."""
    sd = torch.load(path, map_location="cpu", weights_only=True)
    for key in ("net", "model", "ema_model"):
        if isinstance(sd, dict) and key in sd and isinstance(sd[key], dict):
            sd = sd[key]
            break
    sd = {k: v for k, v in sd.items() if not k.startswith(("pixel_head.", "image_token_decoder.", "loss_computer."))}
    res = net.load_state_dict({k: v.float() for k, v in sd.items()}, strict=False)
    assert all(k.startswith("k_embed.") or k == "s_k" for k in res.missing_keys), res.missing_keys
    assert not res.unexpected_keys, res.unexpected_keys
    return net
