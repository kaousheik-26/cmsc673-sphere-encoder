"""
Camera adapter on the SE2 latent: the networks that move SE2 encoder tokens to a new camera.

What it does
    SE2 encodes a 256x256 image to a 16x16 grid of 384-d DINOv3 tokens. The adapter T_theta
    predicts the token grid of the same object seen from other cameras:

        {z_tgt^j} = T_theta({z_src^i, cam_i}, {cam_j})

    `LatentAdapter` (the model used for all reported results) is a transformer over the joint
    sequence [S source views x 256 tokens ; T target views x 256 tokens]:
    - source token = Linear(384 -> W)(DINO token) + Linear(6*p*p -> W)(Plucker patch)
    - target token = learned embedding + Linear(6*p*p -> W)(Plucker patch)
    - every attention block uses PRoPE (projective relative positional encoding, GTA-style):
      per head, half of the channels carry the 4x4 camera projection
      P = [K_ndc R | K_ndc t ; 0 0 0 1] in 4-d blocks (q <- P_i^T q, k <- P_j^-1 k,
      v <- P_j^-1 v, o <- P_i o, so the scores depend on P_i P_j^-1 only); the other half
      carries a 2D RoPE of the patch position.
    - the output head is zero-initialised and adds a residual to a base: the token of the
      FIRST source view at the same grid position. Training therefore starts at "copy the
      source" (the identity map).
    `LatentMLP` is a small per-target-view MLP / MLP-Mixer alternative with the same call
    signature (used only in ablations).

Usage
    from se3d.routes.r3_adapter.model import build_adapter
    net = build_adapter(json.load(open("<run>/config.json"))["args"])   # same architecture as training
    net.load_state_dict(torch.load("<run>/adapter_best.pt", map_location="cpu"))
    tgt_tokens = net(src_tokens, src_K, src_w2c, tgt_K, tgt_w2c)

Inputs / outputs
    src_tokens [B, S, 256, 384] raw SE2 encoder tokens (`SE2.encode_tokens`, not spherified);
    K [B, S|T, 3, 3] pixel intrinsics of a 256x256 image; w2c [B, S|T, 4, 4] OpenCV world-to-camera
    matrices, normalised relative to the first source view (see data.py).
    Output: predicted target tokens [B, T, 256, 384].
"""
import json
import os.path as osp

import torch
import torch.nn as nn
import torch.nn.functional as F


def ndc_projection(K, w2c, width, height):
    """4x4 projection matrices in normalised image coordinates ([-1, 1] across the image).

    Args:
        K: [..., 3, 3] pixel intrinsics.  w2c: [..., 4, 4] world-to-camera.
        width, height: image size in pixels.
    Returns:
        P [..., 4, 4] = [K_ndc @ w2c[:3] ; 0 0 0 1].
    """
    # pixels -> NDC: u_ndc = 2 u / width - 1 (same for v with height)
    Kn = K.clone()
    Kn[..., 0, :] = Kn[..., 0, :] * (2.0 / width)
    Kn[..., 1, :] = Kn[..., 1, :] * (2.0 / height)
    Kn[..., 0, 2] -= 1.0
    Kn[..., 1, 2] -= 1.0
    P = torch.zeros(*K.shape[:-2], 4, 4, device=K.device, dtype=K.dtype)
    P[..., :3, :] = Kn @ w2c[..., :3, :]
    P[..., 3, 3] = 1.0
    return P


def plucker_patches(K, w2c, H, W, patch):
    """Per-pixel Plucker rays (d, o x d) in world space, grouped into patches.

    Args:
        K [B, 3, 3], w2c [B, 4, 4]: cameras.  H, W: image size (H == W).  patch: patch side p.
    Returns:
        [B, (H/p) * (W/p), 6 * p * p]: for every patch, its p*p rays (unit direction d and
        moment o x d, o = camera centre), channel-major inside the patch.
    """
    B = K.shape[0]
    dev = K.device
    # pixel centres (x + 0.5, y + 0.5) in homogeneous form
    ys, xs = torch.meshgrid(torch.arange(H, device=dev) + 0.5, torch.arange(W, device=dev) + 0.5, indexing="ij")
    pix = torch.stack([xs, ys, torch.ones_like(xs)], -1).view(1, -1, 3).expand(B, -1, -1)
    d_cam = pix @ torch.linalg.inv(K).transpose(1, 2)
    R, t = w2c[:, :3, :3], w2c[:, :3, 3]
    d = F.normalize(d_cam @ R, dim=-1)  # R^T d_cam (row form): direction in world space
    o = -(R.transpose(1, 2) @ t[..., None])[..., 0]  # camera centre in world space
    m = torch.cross(o[:, None].expand_as(d), d, dim=-1)
    ray = torch.cat([d, m], -1).view(B, H, W, 6)
    g = H // patch
    # [B, g, p, g, p, 6] -> [B, g*g, 6*p*p]
    ray = ray.view(B, g, patch, g, patch, 6).permute(0, 1, 3, 5, 2, 4).reshape(B, g * g, 6 * patch * patch)
    return ray


def rope_2d(dim, g, device):
    """cos / sin tables for a 2D rotary embedding on a g x g grid.

    The first half of the `dim` channels encodes the column (x), the second half the row (y);
    tables are duplicated for the rotate-half convention of `apply_rope`.
    Returns:
        cos, sin: [g*g, dim] each (row-major grid order).
    """
    half = dim // 2
    freqs = 1.0 / (100.0 ** (torch.arange(0, half, 2, device=device).float() / half))
    pos = torch.arange(g, device=device).float()
    fx = torch.outer(pos, freqs)  # [g, half/2]
    ang_x = fx[None, :, :].expand(g, g, -1)
    ang_y = fx[:, None, :].expand(g, g, -1)
    ang = torch.cat([ang_x, ang_y], -1).reshape(g * g, half)
    ang = torch.cat([ang, ang], -1)  # rotate-half convention
    return ang.cos(), ang.sin()


def apply_rope(x, cos, sin):
    """Rotary embedding (rotate-half convention): pairs channel i with channel i + dim/2."""
    x1, x2 = x.chunk(2, -1)
    rot = torch.cat([-x2, x1], -1)
    return x * cos + rot * sin


class PRoPEAttention(nn.Module):
    """Multi-head self-attention with PRoPE camera encoding on half of each head and 2D RoPE
    on the other half (see the module docstring). Head dim must be a multiple of 8."""

    def __init__(self, width, heads):
        """width: model width; heads: attention heads (head dim = width // heads, a multiple of 8)."""
        super().__init__()
        assert width % heads == 0
        self.h, self.dh = heads, width // heads
        assert self.dh % 8 == 0, "head dim must split into 4-d camera blocks and a RoPE half"
        self.qkv = nn.Linear(width, 3 * width)
        self.proj = nn.Linear(width, width)
        self.qn = nn.LayerNorm(self.dh)
        self.kn = nn.LayerNorm(self.dh)

    def forward(self, x, P, Pinv, cos, sin):
        """x [B,N,W]; P / Pinv [B,N,4,4] per token; cos/sin [N, dh/2] -> [B,N,W]."""
        B, N, _ = x.shape
        q, k, v = self.qkv(x).view(B, N, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)  # [B,h,N,dh]
        q, k = self.qn(q), self.kn(k)
        c = self.dh // 2  # camera half / rope half
        nb = c // 4  # number of 4-d blocks in the camera half

        def cam(t, M):  # apply the per-token 4x4 matrix M [B,N,4,4] to every 4-d block of t [B,h,N,c]
            """Apply the per-token 4x4 camera matrix M [B, N, 4, 4] to every 4-d block of t [B, h, N, c] (the PRoPE camera half)."""
            tb = t.reshape(B, self.h, N, nb, 4)
            return torch.einsum("bnij,bhnkj->bhnki", M, tb).reshape(B, self.h, N, c)

        PT = P.transpose(-1, -2)
        qc, qr = q[..., :c], q[..., c:]
        kc, kr = k[..., :c], k[..., c:]
        vc, vr = v[..., :c], v[..., c:]
        q = torch.cat([cam(qc, PT), apply_rope(qr, cos, sin)], -1)
        k = torch.cat([cam(kc, Pinv), apply_rope(kr, cos, sin)], -1)
        v = torch.cat([cam(vc, Pinv), vr], -1)
        o = F.scaled_dot_product_attention(q, k, v)
        # bring the aggregated camera half back into the query's own frame
        o = torch.cat([cam(o[..., :c], P), o[..., c:]], -1)
        return self.proj(o.transpose(1, 2).reshape(B, N, -1))


class Block(nn.Module):
    """Pre-norm transformer block: PRoPE attention + GELU MLP, both residual."""

    def __init__(self, width, heads, mlp_ratio=4.0):
        """width, heads: as in PRoPEAttention; mlp_ratio: MLP hidden size = mlp_ratio * width."""
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.attn = PRoPEAttention(width, heads)
        self.mlp = nn.Sequential(nn.Linear(width, int(width * mlp_ratio)), nn.GELU(), nn.Linear(int(width * mlp_ratio), width))

    def forward(self, x, P, Pinv, cos, sin):
        """x [B,N,W] -> [B,N,W]; camera / RoPE arguments as in PRoPEAttention."""
        x = x + self.attn(self.n1(x), P, Pinv, cos, sin)
        return x + self.mlp(self.n2(x))


class LatentAdapter(nn.Module):
    """Camera-conditioned transformer that maps source-view SE2 tokens to target-view tokens.

    Args:
        token_dim: SE2 token width (384).  width / depth / heads: transformer size.
        grid: token grid side (16).  image_size: image side in pixels (256); patch = image_size / grid.
        use_prope: False replaces every camera matrix by the identity (ablation "no PRoPE").
    The best checkpoint uses width 640, depth 12, heads 10 (60.6M parameters).
    """

    def __init__(self, token_dim=384, width=512, depth=8, heads=8, grid=16, image_size=256, use_prope=True):
        """Build the token projection, the transformer blocks and the output head (see the class docstring for the arguments)."""
        super().__init__()
        self.grid, self.patch, self.img = grid, image_size // grid, image_size
        self.use_prope = use_prope
        self.src_in = nn.Linear(token_dim, width)
        self.ray_in = nn.Linear(6 * self.patch * self.patch, width)
        self.tgt_emb = nn.Parameter(torch.zeros(1, 1, width))
        self.view_emb = nn.Parameter(torch.zeros(2, width))  # source / target
        self.blocks = nn.ModuleList([Block(width, heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(width)
        self.head = nn.Linear(width, token_dim)
        # zero head -> the adapter starts as "copy the first source view"
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        nn.init.normal_(self.tgt_emb, std=0.02)
        nn.init.normal_(self.view_emb, std=0.02)
        self.heads = heads
        self.width = width

    def forward(self, src_tokens, src_K, src_w2c, tgt_K, tgt_w2c):
        """src_tokens [B,S,256,D] (raw DINO tokens), cameras [B,S|T,3,3]/[B,S|T,4,4]
        -> predicted target tokens [B,T,256,D]."""
        B, S, N, D = src_tokens.shape
        T = tgt_K.shape[1]
        Kall = torch.cat([src_K, tgt_K], 1).flatten(0, 1)
        Wall = torch.cat([src_w2c, tgt_w2c], 1).flatten(0, 1)
        rays = plucker_patches(Kall, Wall, self.img, self.img, self.patch).view(B, S + T, N, -1)
        # input tokens: sources carry content + rays, targets carry a learned query + rays
        xs = self.src_in(src_tokens) + self.ray_in(rays[:, :S]) + self.view_emb[0]
        xt = self.tgt_emb.expand(B, T * N, -1).view(B, T, N, -1) + self.ray_in(rays[:, S:]) + self.view_emb[1]
        x = torch.cat([xs, xt], 1).flatten(1, 2)  # [B,(S+T)N,W]
        if self.use_prope:
            P = ndc_projection(Kall, Wall, self.img, self.img).view(B, S + T, 4, 4)
        else:
            P = torch.eye(4, device=x.device).expand(B, S + T, 4, 4)
        Pinv = torch.linalg.inv(P)
        # one camera matrix per view, repeated for its N tokens
        P = P[:, :, None].expand(B, S + T, N, 4, 4).reshape(B, (S + T) * N, 4, 4)
        Pinv = Pinv[:, :, None].expand(B, S + T, N, 4, 4).reshape(B, (S + T) * N, 4, 4)
        cos, sin = rope_2d(self.width // self.heads // 2, self.grid, x.device)
        cos, sin = cos.repeat(S + T, 1), sin.repeat(S + T, 1)
        for blk in self.blocks:
            x = blk(x, P, Pinv, cos, sin)
        out = self.head(self.norm(x)).view(B, S + T, N, D)[:, S:]
        base = src_tokens[:, :1].expand(B, T, N, D)  # residual on the first source view
        return base + out


class MixerBlock(nn.Module):
    """MLP-Mixer block: optional token-mixing MLP across the grid, then a channel MLP."""

    def __init__(self, width, n_tokens, token_mixing=True, mlp_ratio=4.0):
        """width: channels; n_tokens: tokens in the grid; token_mixing: add the MLP across tokens; mlp_ratio: channel MLP size."""
        super().__init__()
        self.token_mixing = token_mixing
        if token_mixing:
            self.n1 = nn.LayerNorm(width)
            self.tok = nn.Sequential(nn.Linear(n_tokens, 2 * n_tokens), nn.GELU(), nn.Linear(2 * n_tokens, n_tokens))
        self.n2 = nn.LayerNorm(width)
        self.ch = nn.Sequential(nn.Linear(width, int(width * mlp_ratio)), nn.GELU(), nn.Linear(int(width * mlp_ratio), width))

    def forward(self, x):
        """x [B,N,W] -> [B,N,W]."""
        if self.token_mixing:
            x = x + self.tok(self.n1(x).transpose(1, 2)).transpose(1, 2)
        return x + self.ch(self.n2(x))


class LatentMLP(nn.Module):
    """Small camera-conditioned MLP alternative to LatentAdapter (same forward signature).
    Each target view is processed on its own: per token, input = source token + the source and
    target Plucker rays of that patch + a learned position embedding.
    kind='token': per-token MLP only (cannot move content between tokens).
    kind='mixer': MLP-Mixer blocks (token-mixing MLP across the 16x16 grid + channel MLP).
    Only the first source view is used."""

    def __init__(self, token_dim=384, width=384, depth=4, grid=16, image_size=256, kind="mixer"):
        """Build the per-token input projection, the blocks of the chosen kind and the output head."""
        super().__init__()
        self.grid, self.patch, self.img = grid, image_size // grid, image_size
        n = grid * grid
        self.src_in = nn.Linear(token_dim, width)
        self.ray_src = nn.Linear(6 * self.patch * self.patch, width)
        self.ray_tgt = nn.Linear(6 * self.patch * self.patch, width)
        self.pos = nn.Parameter(torch.zeros(1, n, width))
        nn.init.normal_(self.pos, std=0.02)
        self.blocks = nn.ModuleList([MixerBlock(width, n, token_mixing=(kind == "mixer")) for _ in range(depth)])
        self.norm = nn.LayerNorm(width)
        self.head = nn.Linear(width, token_dim)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, src_tokens, src_K, src_w2c, tgt_K, tgt_w2c):
        """Same arguments and output as LatentAdapter.forward."""
        B, S, N, D = src_tokens.shape
        T = tgt_K.shape[1]
        rs = plucker_patches(src_K[:, 0], src_w2c[:, 0], self.img, self.img, self.patch).view(B, 1, N, -1)
        rt = plucker_patches(tgt_K.flatten(0, 1), tgt_w2c.flatten(0, 1), self.img, self.img, self.patch).view(B, T, N, -1)
        x = self.src_in(src_tokens[:, :1]) + self.ray_src(rs) + self.ray_tgt(rt) + self.pos[:, None]  # [B,T,N,W]
        x = x.flatten(0, 1)
        for blk in self.blocks:
            x = blk(x)
        out = self.head(self.norm(x)).view(B, T, N, D)
        return src_tokens[:, :1].expand(B, T, N, D) + out


def build_adapter(a):
    """Adapter from a training-args dict (config.json "args"); defaults = the original transformer.

    Keys read: arch ("transformer" | "mixer" | "token"), width, depth, heads, no_prope.
    """
    arch = a.get("arch", "transformer")
    if arch == "transformer":
        return LatentAdapter(width=a.get("width", 512), depth=a.get("depth", 8), heads=a.get("heads", 8),
                             use_prope=not a.get("no_prope", False))
    return LatentMLP(width=a.get("width", 384), depth=a.get("depth", 4), kind=arch)


def load_train_args(adapter_path, default=None):
    """Training args of a checkpoint: the "args" of the config.json next to it, else `default`.

    Every script that loads an adapter uses this so the architecture and the camera
    normalisation always match the run that produced the checkpoint.
    """
    cfg = osp.join(osp.dirname(adapter_path), "config.json")
    if osp.exists(cfg):
        with open(cfg) as f:
            return json.load(f)["args"]
    return {} if default is None else default
