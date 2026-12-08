"""
R4 model: an LVSM decoder-only transformer that predicts a target view as an SE2 sphere latent.

    z_tgt = T_theta({x_i, rays_i}_inputs, rays_tgt)  ->  spherify  ->  SE2 decoder  ->  image

Same body as LVSM (Jin et al., "LVSM", scene decoder-only, 256 px): input views are
patchified (8 px) RGB + Plucker rays [o x d, d], target views are patchified Plucker rays,
24 pre-norm blocks (d 768, QK-RMSNorm), one sequence per target view
[input tokens ; 1024 target tokens]. Parameter names match LVSM's checkpoint, so
`load_lvsm` starts from the released weights (attention runs through torch SDPA instead of
xformers; same maths). New: `latent_head` maps each 2x2 group of target tokens (32x32 grid)
to one SE2 latent token (16x16 grid, 384 channels). `pixel_head` is LVSM's own pixel
decoder, kept frozen only to report the original LVSM render as a baseline.

Usage (import only; no command line):

    from se3d.routes.r4_lvsm.model import LVSMSphere, load_lvsm, LVSM_CKPT
    net = load_lvsm(LVSMSphere(), LVSM_CKPT)          # or net.load_state_dict(torch.load("<run>/model_last.pt"))
    z = net(img_in, ray_in, ray_tgt)                   # raw SE2 tokens [B, Vt, 256, 384]
    x = se2.to01(se2.decode(se2.spherify(z[0])))       # images [Vt, 3, 256, 256] in [0, 1]

Inputs: img_in [B, Vi, 3, H, W] in [0, 1]; ray_in [B, Vi, 6, H, W]; ray_tgt [B, Vt, 6, H, W]
(rays from `data.plucker`). Output: raw (not yet spherified) SE2 latent tokens.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint
from einops import rearrange, repeat
from einops.layers.torch import Rearrange

# released LVSM scene-level decoder-only checkpoint (256 px); the starting point of every R4 run
LVSM_CKPT = "/fs/vulcan-scratch/vinayakg/3dlatentanalysis/checkpoints/scene_decoder_only_256.pt"


class RMSNorm(nn.Module):
    """RMS normalisation over the last dimension with a learned gain (computed in fp32, as in LVSM)."""

    def __init__(self, dim, eps=1e-5):
        """dim: feature size; eps: small number that keeps the division stable."""
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        """x [..., dim] -> same shape and dtype, every vector scaled to RMS 1 then multiplied by `weight`."""
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)).type_as(x) * self.weight.type_as(x)


class Attention(nn.Module):
    """Multi-head self-attention with RMS-normalised queries and keys (QK-norm), no biases."""

    def __init__(self, dim, head_dim):
        """dim: model width; head_dim: channels per attention head (heads = dim // head_dim)."""
        super().__init__()
        self.head_dim = head_dim
        self.to_qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.fc = nn.Linear(dim, dim, bias=False)
        self.q_norm, self.k_norm = RMSNorm(head_dim), RMSNorm(head_dim)

    def forward(self, x):
        """x [B, L, dim] -> [B, L, dim]; full (non-causal) attention over all L tokens."""
        q, k, v = (rearrange(t, "b l (h d) -> b h l d", d=self.head_dim) for t in self.to_qkv(x).chunk(3, -1))
        q, k = self.q_norm(q), self.k_norm(k)
        return self.fc(rearrange(F.scaled_dot_product_attention(q, k, v), "b h l d -> b l (h d)"))


class MLP(nn.Module):
    """Two-layer GELU MLP without biases (hidden size ratio * dim)."""

    def __init__(self, dim, ratio=4):
        """dim: model width; ratio: hidden size of the MLP = ratio * dim."""
        super().__init__()
        # the trailing Dropout(0) only keeps the module indices of LVSM's checkpoint (mlp.0 / mlp.2)
        self.mlp = nn.Sequential(nn.Linear(dim, dim * ratio, bias=False), nn.GELU(), nn.Linear(dim * ratio, dim, bias=False), nn.Dropout(0.0))

    def forward(self, x):
        """x [..., dim] -> [..., dim]."""
        return self.mlp(x)


class Block(nn.Module):
    """Pre-norm transformer block: x + Attn(LN(x)), then x + MLP(LN(x))."""

    def __init__(self, dim, head_dim):
        """dim: model width; head_dim: channels per attention head. LayerNorms have no bias, as in LVSM."""
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(dim, bias=False), nn.LayerNorm(dim, bias=False)
        self.attn, self.mlp = Attention(dim, head_dim), MLP(dim)

    def forward(self, x):
        """x [B, L, dim] -> [B, L, dim]."""
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


def _tokenizer(in_ch, patch, d):
    """Patchify [B, V, in_ch, H, W] into non-overlapping patch x patch tiles (row-major) and project each to d
    channels -> [B*V, (H/patch)*(W/patch), d]."""
    return nn.Sequential(Rearrange("b v c (hh ph) (ww pw) -> (b v) (hh ww) (ph pw c)", ph=patch, pw=patch),
                         nn.Linear(in_ch * patch * patch, d, bias=False))


class LVSMSphere(nn.Module):
    """LVSM decoder-only body + a new head that outputs SE2 latent tokens for each target view.

    Defaults are the released LVSM-256 sizes (d 768, 24 layers, 8 px patches) and the SE2 latent shape
    (16 x 16 tokens x 384). `image_size // patch` must be a multiple of `grid`; r = image_size / patch / grid
    target tokens per side are merged into one latent token.
    """

    def __init__(self, d=768, head_dim=64, n_layer=24, patch=8, image_size=256, token_dim=384, grid=16):
        """Build the LVSM body (names match the released checkpoint), LVSM's pixel head and our new SE2-latent head."""
        super().__init__()
        self.patch, self.image_size, self.grid = patch, image_size, grid
        self.r = image_size // patch // grid  # LVSM target tokens per latent token, per side (2)
        self.image_tokenizer = _tokenizer(9, patch, d)  # RGB (3) + Plucker ray (6)
        self.target_pose_tokenizer = _tokenizer(6, patch, d)  # Plucker ray only
        self.transformer_blocks = nn.ModuleList([Block(d, head_dim) for _ in range(n_layer)])
        self.transformer_input_layernorm = nn.LayerNorm(d, bias=False)
        self.latent_head = nn.Sequential(nn.LayerNorm(d * self.r * self.r, bias=False), nn.Linear(d * self.r * self.r, token_dim))
        self.pixel_head = nn.Sequential(nn.LayerNorm(d, bias=False), nn.Linear(d, patch * patch * 3, bias=False), nn.Sigmoid())
        self.pixel_head.requires_grad_(False)  # baseline only: never trained here
        for m in self.modules():  # LVSM init (overwritten by load_lvsm)
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def body(self, img_in, ray_in, ray_tgt, checkpoint=False):
        """img_in [B,Vi,3,H,W] in [0,1]; ray_in [B,Vi,6,H,W]; ray_tgt [B,Vt,6,H,W] -> target tokens [B*Vt, (H/p)(W/p), d].

        Each target view is its own sequence [all input tokens ; this target's tokens], so target views never
        attend to each other. checkpoint=True recomputes block activations in the backward pass (saves memory).
        """
        B, Vi = img_in.shape[:2]
        Vt = ray_tgt.shape[1]
        x_in = self.image_tokenizer(torch.cat([img_in * 2 - 1, ray_in], 2))  # [B*Vi, n, d]; RGB to [-1, 1] as in LVSM
        n = x_in.shape[1]
        x_in = repeat(x_in.reshape(B, Vi * n, -1), "b l d -> (b v) l d", v=Vt)  # copy the input tokens once per target view
        x = self.transformer_input_layernorm(torch.cat([x_in, self.target_pose_tokenizer(ray_tgt)], 1))
        for blk in self.transformer_blocks:
            x = torch.utils.checkpoint.checkpoint(blk, x, use_reentrant=False) if checkpoint else blk(x)
        return x[:, Vi * n:]  # keep only the target tokens

    def forward(self, img_in, ray_in, ray_tgt, checkpoint=False):
        """-> raw (not spherified) SE2 latent tokens [B, Vt, grid*grid, token_dim]."""
        B, Vt = ray_tgt.shape[:2]
        t = self.body(img_in, ray_in, ray_tgt, checkpoint)
        g = self.image_size // self.patch
        # concatenate each r x r group of neighbouring target tokens (32x32 grid) into one vector (16x16 grid)
        t = rearrange(t, "n (h r1 w r2) d -> n (h w) (r1 r2 d)", h=g // self.r, r1=self.r, w=g // self.r, r2=self.r)
        return self.latent_head(t).view(B, Vt, self.grid * self.grid, -1)

    @torch.no_grad()
    def render_pixels(self, img_in, ray_in, ray_tgt):
        """Original LVSM render through its own pixel head -> [B, Vt, 3, H, W] in [0,1]."""
        B, Vt = ray_tgt.shape[:2]
        g = self.image_size // self.patch
        px = self.pixel_head(self.body(img_in, ray_in, ray_tgt))
        return rearrange(px, "(b v) (h w) (p1 p2 c) -> b v c (h p1) (w p2)", b=B, v=Vt, h=g, w=g, p1=self.patch, p2=self.patch, c=3)


def load_lvsm(net, path):
    """Load LVSM decoder-only weights into `net` (an LVSMSphere) and return it.

    LVSM's `image_token_decoder` becomes `pixel_head`; LVSM's loss modules are dropped. Asserts that only
    `latent_head` is left untrained, so a wrong checkpoint cannot pass silently.
    """
    sd = torch.load(path, map_location="cpu", weights_only=True)["model"]
    sd = {k.replace("image_token_decoder.", "pixel_head."): v for k, v in sd.items() if not k.startswith("loss_computer.")}
    res = net.load_state_dict(sd, strict=False)
    assert all(k.startswith("latent_head.") for k in res.missing_keys), res.missing_keys
    assert not res.unexpected_keys, res.unexpected_keys
    return net
