"""
SE3D networks: a second sphere encoder that lives on top of the 12 SE2 view latents of an object.

An object is described by K ring views (K = 12 in all our runs). The frozen SE2 encoder turns each view into a
latent of N = 256 tokens x C_in = 384 channels. `Sphere3D` maps the stack [B, K, N, C_in] to ONE object latent on its
own sphere and back:

    encode : [B, K, N, 384] --linear--> d --(+ learned view/token position)--> transformer blocks --> C_lat per token
             (Fourier mode: the K view slots are projected onto `n_harm` azimuthal harmonics) --> spherify
    decode : object latent --(harmonics -> K view slots)--> linear --> d --(+ position + noise-angle embedding
             [+ caption embedding])--> transformer blocks --> 384 per token --> spherify each view latent

Transformer blocks alternate "frame" attention (one view's 256 tokens only) and "global" attention (all K*256
tokens) when attn == "alt" (VGGT-style). The decoder can be conditioned on a text embedding (classifier-free
guidance uses a learned "null" embedding) and, with `inject=True`, the angle + caption embedding is added before
every decoder block through zero-initialised linear layers.

Best configuration (see README.md): arch="fourier", n_harm=5, attn="alt", d=512, depth=6, cond_dim=768, inject=True
(optionally d_depth=12). `Sphere3DQ` (view-free query latent) and `MVDisc` (GAN discriminator) are ablations that are
kept so the corresponding checkpoints and training options keep working; they are not part of the best model.

Usage (import):
    from se3d.routes.r5_se3d.model import build_se3d, load_se3d, sph
    m = build_se3d({"arch": "fourier", "n_harm": 5, "attn": "alt", "cond_dim": 768, "inject": True}, K=12)
    obj = m.encode(view_latents)                     # [B, 5*256, 48] on the object sphere
    views = m.decode(obj, angle_deg, caption_emb)    # [B, 12, 256, 384], each view latent on SE2's sphere
    m, ckpt = load_se3d("se3d_clean_inj_ema_s60000.pt", device="cuda")
"""
import math

import torch
import torch.nn as nn


def sph(z):
    """Global spherify (Sphere Encoder convention): rescale every sample so that its flattened vector has
    length sqrt(dim). z: [B, ...] -> same shape."""
    f = z.flatten(1)
    return (f * math.sqrt(f.shape[1]) / f.norm(dim=1, keepdim=True).clamp_min(1e-6)).view_as(z)


def anchor_w(a_deg, c=70.0):
    """Soft switch between the reconstruction losses (small noise angles) and the latent-consistency loss
    (large angles): sigmoid(-(a - c) / 1.25), i.e. ~1 below c degrees and ~0 above (SE's 70-5-soft schedule)."""
    return torch.sigmoid(-(a_deg - c) / 1.25)


def fourier_basis(K, n_harm):
    """Orthonormal azimuthal basis [n_harm, K] over K equally spaced ring views.

    Rows: the constant (DC) row, then cos/sin pairs of increasing frequency; when n_harm == K and K is even, the
    alternating (Nyquist) row completes the basis. Projecting the K view slots onto these rows keeps only the
    smooth variation of the object latent around the ring."""
    kk = torch.arange(K, dtype=torch.float32)
    rows = [torch.full((K,), 1 / math.sqrt(K))]
    for j in range(1, (n_harm - 1) // 2 + 1):
        rows += [math.sqrt(2 / K) * torch.cos(2 * math.pi * j * kk / K), math.sqrt(2 / K) * torch.sin(2 * math.pi * j * kk / K)]
    if len(rows) < n_harm and K % 2 == 0:  # even H = K: the alternating (Nyquist) row
        rows.append(torch.cos(math.pi * kk) / math.sqrt(K))
    return torch.stack(rows[:n_harm])


def _block(d, heads):
    """Pre-norm transformer block used everywhere in this file."""
    return nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0, activation="gelu", batch_first=True, norm_first=True)


def angle_features(a_deg):
    """Sinusoidal features of the noise angle (degrees): [B] -> [B, 64] (32 frequencies, sin and cos)."""
    f = torch.exp(-math.log(1e4) * torch.arange(32, device=a_deg.device) / 32)
    t = a_deg[:, None] * f[None]
    return torch.cat([t.sin(), t.cos()], 1)


class Sphere3D(nn.Module):
    """SE3D encoder/decoder over K view latents (see the module docstring).

    Args:
        K, N, C_in: number of views, tokens per view, channels per token of the SE2 latents (12, 256, 384).
        d, depth, heads: transformer width, encoder depth, attention heads.
        C_lat: channels per token of the object latent.
        attn: "alt" = alternating frame/global attention, "global" = global attention in every block.
        n_harm: > 0 keeps only n_harm azimuthal harmonics of the K view slots (Fourier object latent).
        cond_dim: > 0 conditions the decoder on a text embedding of this size (learned null embedding for CFG).
        d_depth: decoder depth if it differs from `depth` (grown decoders, see `init_grown`).
        inject: add the angle (+ caption) embedding before every decoder block (zero-initialised), not only at the input.
    """

    def __init__(self, K=8, N=256, C_in=384, d=512, depth=6, heads=8, C_lat=48, attn="global", n_harm=0, cond_dim=0, d_depth=0, inject=False):
        """Build the layers (see the class docstring for the arguments)."""
        super().__init__()
        d_depth = d_depth or depth
        self.cond_dim = cond_dim
        if cond_dim:
            self.cond = nn.Sequential(nn.Linear(cond_dim, d), nn.SiLU(), nn.Linear(d, d))
            self.null = nn.Parameter(torch.zeros(cond_dim))  # the "no caption" embedding (classifier-free guidance)
        self.K, self.N, self.C_in, self.C_lat, self.n_lat = K, N, C_in, C_lat, K * N
        self.n_harm = n_harm
        if n_harm:
            self.register_buffer("basis", fourier_basis(K, n_harm))  # [H, K], orthonormal rows
            self.n_lat = n_harm * N
        self.alt = attn == "alt"  # even blocks: frame attention; odd blocks: global attention
        self.pos = nn.Parameter(torch.randn(1, K * N, d) * 0.02)  # learned view x token position
        self.e_in, self.e_blocks, self.e_out = nn.Linear(C_in, d), nn.ModuleList([_block(d, heads) for _ in range(depth)]), nn.Sequential(nn.LayerNorm(d), nn.Linear(d, C_lat))
        self.d_in, self.d_blocks, self.d_out = nn.Linear(C_lat, d), nn.ModuleList([_block(d, heads) for _ in range(d_depth)]), nn.Sequential(nn.LayerNorm(d), nn.Linear(d, C_in))
        self.inject = inject
        if inject:
            self.inj = nn.ModuleList([nn.Linear(d, d) for _ in range(d_depth)])
            for l in self.inj:  # zero-init: a model with inject computes exactly what the model without it did
                nn.init.zeros_(l.weight); nn.init.zeros_(l.bias)
        self.ang = nn.Sequential(nn.Linear(64, d), nn.SiLU(), nn.Linear(d, d))

    def run(self, blocks, h, e=None):
        """Apply `blocks` to h [B, K*N, d]; e [B, d] is added before each block when given (decoder with inject)."""
        for i, b in enumerate(blocks):
            if e is not None:
                h = h + self.inj[i](e)[:, None]
            if self.alt and i % 2 == 0:  # frame attention: one view's N tokens at a time
                h = b(h.reshape(-1, self.N, h.shape[-1])).reshape(h.shape)
            else:  # global attention over all K*N tokens
                h = b(h)
        return h

    def encode(self, zv):
        """SE2 view latents [B, K, N, C_in] -> object latent [B, n_lat, C_lat] on the object sphere."""
        h = self.run(self.e_blocks, self.e_in(zv.flatten(1, 2) / math.sqrt(self.C_in)) + self.pos)
        out = self.e_out(h)
        if self.n_harm:  # view slots -> harmonics
            out = torch.einsum("hk,bknc->bhnc", self.basis.to(out.dtype), out.view(out.shape[0], self.K, self.N, -1)).flatten(1, 2)
        return sph(out)

    def decode(self, z, a_deg, c=None):
        """Object latent z [B, n_lat, C_lat] at noise angle a_deg [B] (degrees), caption embedding c [B, cond_dim]
        (None = the learned null) -> K view latents [B, K, N, C_in], each on SE2's per-view sphere."""
        if self.n_harm:  # harmonics -> smooth view slots (rescaled so slot entries keep RMS ~1)
            z = torch.einsum("hk,bhnc->bknc", self.basis.to(z.dtype), z.view(z.shape[0], self.n_harm, self.N, -1)).flatten(1, 2) * math.sqrt(self.K / self.n_harm)
        e = self.ang(angle_features(a_deg))
        if self.cond_dim:
            e = e + self.cond(self.null.to(z.dtype).expand(z.shape[0], -1) if c is None else c.to(z.dtype))
        h = self.run(self.d_blocks, self.d_in(z) + self.pos + e[:, None], e if self.inject else None)
        out = self.d_out(h).view(z.shape[0], self.K, self.N, self.C_in)
        return sph(out.flatten(0, 1)).view_as(out)


class Sphere3DQ(nn.Module):
    """ABLATION (--arch q, not the best model): view-free object latent. M learned queries read all K*N view tokens by
    cross-attention and form the object latent [M, C_lat]; the decoder's K*N view-slot queries cross-attend to the same
    M latent tokens in every block. Kept so these checkpoints and the training option keep working."""

    def __init__(self, K=12, N=256, C_in=384, d=512, depth=6, heads=8, C_lat=64, M=256, pool_depth=2):
        """Build the layers: view-token encoder, M learned queries, latent blocks and cross-attention decoder."""
        super().__init__()
        self.K, self.N, self.C_in, self.C_lat, self.n_lat = K, N, C_in, C_lat, M
        dec = lambda: nn.TransformerDecoderLayer(d, heads, 4 * d, dropout=0.0, activation="gelu", batch_first=True, norm_first=True)
        self.pos = nn.Parameter(torch.randn(1, K * N, d) * 0.02)
        self.e_in, self.e_blocks = nn.Linear(C_in, d), nn.ModuleList([_block(d, heads) for _ in range(depth)])
        self.q, self.e_pool = nn.Parameter(torch.randn(1, M, d) * 0.02), nn.ModuleList([dec() for _ in range(pool_depth)])
        self.e_out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, C_lat))
        self.d_in, self.lpos = nn.Linear(C_lat, d), nn.Parameter(torch.randn(1, M, d) * 0.02)
        self.d_lat, self.d_blocks = nn.ModuleList([_block(d, heads) for _ in range(pool_depth)]), nn.ModuleList([dec() for _ in range(depth)])
        self.d_out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, C_in))
        self.ang = nn.Sequential(nn.Linear(64, d), nn.SiLU(), nn.Linear(d, d))

    def encode(self, zv):
        """[B, K, N, C_in] -> [B, M, C_lat] on the object sphere."""
        B = zv.shape[0]
        h = self.e_in(zv.flatten(1, 2) / math.sqrt(self.C_in)) + self.pos
        for i, b in enumerate(self.e_blocks):
            h = b(h.reshape(-1, self.N, h.shape[-1])).reshape(h.shape) if i % 2 == 0 else b(h)
        q = self.q.expand(B, -1, -1)
        for b in self.e_pool:
            q = b(q, h)
        return sph(self.e_out(q))

    def decode(self, z, a_deg):
        """[B, M, C_lat] -> [B, K, N, C_in] on SE2's per-view sphere."""
        B, d = z.shape[0], self.pos.shape[-1]
        ae = self.ang(angle_features(a_deg))[:, None]
        lat = self.d_in(z) + self.lpos + ae
        for b in self.d_lat:
            lat = b(lat)
        h = self.pos.expand(B, -1, -1) + ae
        mem_f = lat.repeat_interleave(self.K, 0)  # frame blocks: each view reads the same latent
        for i, b in enumerate(self.d_blocks):
            h = b(h.reshape(B * self.K, self.N, d), mem_f).reshape(B, self.K * self.N, d) if i % 2 == 0 else b(h, lat)
        out = self.d_out(h).view(B, self.K, self.N, self.C_in)
        return sph(out.flatten(0, 1)).view_as(out)


class MVDisc(nn.Module):
    """ABLATION (--gan_w > 0, not used by the best model): multi-view discriminator on K SE2 latents [B, K, N, C];
    alternating frame/global attention, mean + max pooling -> one logit per object."""

    def __init__(self, K=12, N=256, C_in=384, d=256, depth=4, heads=4):
        """Build the layers: token projection, position, transformer blocks and a linear head on mean + max pooling."""
        super().__init__()
        self.N, self.C_in = N, C_in
        self.inp, self.pos = nn.Linear(C_in, d), nn.Parameter(torch.randn(1, K * N, d) * 0.02)
        self.blocks, self.norm, self.head = nn.ModuleList([_block(d, heads) for _ in range(depth)]), nn.LayerNorm(d), nn.Linear(2 * d, 1)

    def forward(self, zv):
        """[B, K, N, C] -> [B] logits."""
        h = self.inp(zv.flatten(1, 2) / math.sqrt(self.C_in)) + self.pos
        for i, b in enumerate(self.blocks):
            h = b(h.reshape(-1, self.N, h.shape[-1])).reshape(h.shape) if i % 2 == 0 else b(h)
        h = self.norm(h)
        return self.head(torch.cat([h.mean(1), h.amax(1)], 1))[:, 0]


def build_se3d(cfg, K=12):
    """Build a model from the `model_cfg` dict stored in every checkpoint (missing keys = defaults of the first runs)."""
    cfg = cfg or {}
    if cfg.get("arch", "grid") == "q":
        return Sphere3DQ(K=K, C_lat=cfg.get("c_lat", 64), M=cfg.get("n_query", 256))
    return Sphere3D(K=K, attn=cfg.get("attn", "alt"), n_harm=cfg.get("n_harm", 0) if cfg.get("arch") == "fourier" else 0,
                    d=cfg.get("d_model", 512), depth=cfg.get("depth", 6), heads=cfg.get("heads", 8), cond_dim=cfg.get("cond_dim", 0),
                    d_depth=cfg.get("d_depth", 0), inject=cfg.get("inject", False))


def init_grown(m, missing):
    """Decoder blocks that were missing from the --init checkpoint start as identity (zero attention-out and MLP-out
    weights), so a grown model computes exactly what the smaller one did at step 0. Returns the new block indices."""
    new = sorted({int(k.split(".")[1]) for k in missing if k.startswith("d_blocks.")})
    for i in new:
        b = m.d_blocks[i]
        for l in (b.self_attn.out_proj, b.linear2):
            nn.init.zeros_(l.weight); nn.init.zeros_(l.bias)
    return new


def load_se3d(path, key="ema", device="cuda"):
    """Load any SE3D checkpoint -> (model in eval mode on `device`, checkpoint dict). Uses the EMA weights by default."""
    ck = torch.load(path, map_location=device, weights_only=False)
    m = build_se3d(ck.get("model_cfg"), K=len(ck.get("views", list(range(12))))).to(device).eval()
    m.load_state_dict(ck[key] if key in ck else ck.get("ema", ck.get("model")))
    return m, ck
