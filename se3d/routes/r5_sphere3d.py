"""
R5: a sphere encoder one level up ("sphere of spheres"). An object = K ring views (--views) -> frozen SE2 encoder
-> K x (256 x 384) latents. A second sphere encoder maps that stack to its own sphere (K*256 tokens x C);
its decoder recovers the K SE2 latents from a noisy point, trained with SE's own recipe:
  z_noisy = cos(a) z + sin(a) e, a ~ U[0, 90 deg], decoder conditioned on a;
  low-angle weight w = sigmoid(-(a - 70) / 1.25) (SE's 70-5-soft anchor):
    w * [ L1 on the SE2 latents + L1 + LPIPS on images from the frozen SE2 decoder ]   (reconstruction)
  (1 - w) * 0.1 * (1 - cos(E3(decoded stack), z_clean))                                  (latent consistency)
Sampling (SE): decode spherify(noise) at a = 85; extra steps re-encode, rotate toward new noise by 85, decode.
Modes:
  --objects o1 [o2 ..]          overfit on a few objects (test = the same objects)
  --split split.json            many objects: train on split["train"], evaluate on split["test"] (held-out objects)
  --make_split split.json       pick --n_test diverse test objects (k-means on SE2 features) from --obj_list
  --selftest                    CPU shape check of the model only
Multi-GPU: run under torchrun; gradients are averaged over ranks, rank 0 evaluates and saves.
Resume: --ckpt holds model + EMA + optimizer + step; a restarted job continues from it.
"""
import argparse
import contextlib
import copy
import datetime
import json
import math
import os
import os.path as osp
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

OBJ_ROOT = "/fs/nexus-scratch/vinayakg/se3d/data/objaverse_ccby"
RING = list(range(0, 24, 3))  # G-Objaverse views 0-23 = upper ring, 15 deg apart -> every 45 deg (elev 5-27 deg, per object)


def sph(z):  # global spherify, radius sqrt(dim) (SE convention)
    f = z.flatten(1)
    return (f * math.sqrt(f.shape[1]) / f.norm(dim=1, keepdim=True).clamp_min(1e-6)).view_as(z)


def anchor_w(a_deg, c=70.0):  # SE: weight_anchor_cutoff_params 70-5-soft (c = cut-off angle)
    return torch.sigmoid(-(a_deg - c) / 1.25)


class Sphere3D(nn.Module):
    def __init__(self, K=8, N=256, C_in=384, d=512, depth=6, heads=8, C_lat=48, attn="global", n_harm=0, cond_dim=0, d_depth=0, inject=False):
        super().__init__()
        d_depth = d_depth or depth  # decoder depth (grown models: extra blocks start as identity, see init_grown)
        self.cond_dim = cond_dim  # > 0: decoder conditioned on a text embedding (classifier-free guidance; learned null)
        if cond_dim:
            self.cond = nn.Sequential(nn.Linear(cond_dim, d), nn.SiLU(), nn.Linear(d, d))
            self.null = nn.Parameter(torch.zeros(cond_dim))
        self.K, self.N, self.C_in, self.C_lat, self.n_lat = K, N, C_in, C_lat, K * N
        self.n_harm = n_harm  # > 0: azimuthal Fourier latent - only n_harm low harmonics over the K ring views are kept
        if n_harm:
            kk = torch.arange(K, dtype=torch.float32)
            rows = [torch.full((K,), 1 / math.sqrt(K))]
            for j in range(1, (n_harm - 1) // 2 + 1):
                rows += [math.sqrt(2 / K) * torch.cos(2 * math.pi * j * kk / K), math.sqrt(2 / K) * torch.sin(2 * math.pi * j * kk / K)]
            if len(rows) < n_harm and K % 2 == 0:  # even H = K: the alternating (Nyquist) row
                rows.append(torch.cos(math.pi * kk) / math.sqrt(K))
            self.register_buffer("basis", torch.stack(rows[:n_harm]))  # [H, K], orthonormal rows
            self.n_lat = n_harm * N
        self.alt = attn == "alt"  # VGGT-style: even blocks attend within each view (frame), odd blocks across all views (global)
        blk = lambda: nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0, activation="gelu", batch_first=True, norm_first=True)
        self.pos = nn.Parameter(torch.randn(1, K * N, d) * 0.02)  # view x token position (learned)
        self.e_in, self.e_blocks, self.e_out = nn.Linear(C_in, d), nn.ModuleList([blk() for _ in range(depth)]), nn.Sequential(nn.LayerNorm(d), nn.Linear(d, C_lat))
        self.d_in, self.d_blocks, self.d_out = nn.Linear(C_lat, d), nn.ModuleList([blk() for _ in range(d_depth)]), nn.Sequential(nn.LayerNorm(d), nn.Linear(d, C_in))
        self.inject = inject  # True: angle + caption embedding is added before EVERY decoder block (zero-init), not only at the input
        if inject:
            self.inj = nn.ModuleList([nn.Linear(d, d) for _ in range(d_depth)])
            for l in self.inj:
                nn.init.zeros_(l.weight); nn.init.zeros_(l.bias)
        self.ang = nn.Sequential(nn.Linear(64, d), nn.SiLU(), nn.Linear(d, d))

    def run(self, blocks, h, e=None):  # h [B, K*N, d]; e [B, d] = per-block injection (decoder with inject)
        for i, b in enumerate(blocks):
            if e is not None:
                h = h + self.inj[i](e)[:, None]
            if self.alt and i % 2 == 0:  # frame attention: one view's N tokens at a time
                h = b(h.reshape(-1, self.N, h.shape[-1])).reshape(h.shape)
            else:  # global attention over all K*N tokens
                h = b(h)
        return h

    def encode(self, zv):  # [B, K, N, C_in] (SE2 latents) -> [B, K*N, C_lat] on the 3D sphere
        h = self.run(self.e_blocks, self.e_in(zv.flatten(1, 2) / math.sqrt(self.C_in)) + self.pos)
        out = self.e_out(h)
        if self.n_harm:  # slots -> harmonics
            out = torch.einsum("hk,bknc->bhnc", self.basis.to(out.dtype), out.view(out.shape[0], self.K, self.N, -1)).flatten(1, 2)
        return sph(out)

    def decode(self, z, a_deg, c=None):  # z [B, n_lat, C_lat], a_deg [B], c [B, cond_dim] or None (= null) -> [B, K, N, C_in]
        f = torch.exp(-math.log(1e4) * torch.arange(32, device=z.device) / 32)
        t = a_deg[:, None] * f[None]
        if self.n_harm:  # harmonics -> smooth slots (rescaled so slot entries keep RMS ~1)
            z = torch.einsum("hk,bhnc->bknc", self.basis.to(z.dtype), z.view(z.shape[0], self.n_harm, self.N, -1)).flatten(1, 2) * math.sqrt(self.K / self.n_harm)
        e = self.ang(torch.cat([t.sin(), t.cos()], 1))
        if self.cond_dim:
            e = e + self.cond(self.null.to(z.dtype).expand(z.shape[0], -1) if c is None else c.to(z.dtype))
        h = self.run(self.d_blocks, self.d_in(z) + self.pos + e[:, None], e if self.inject else None)
        out = self.d_out(h).view(z.shape[0], self.K, self.N, self.C_in)
        return sph(out.flatten(0, 1)).view_as(out)


class Sphere3DQ(nn.Module):
    """View-free object latent (--arch q): M learned queries read all K*N view tokens by cross-attention and form the object
    latent [M, C_lat] on one sphere (no latent token belongs to a view). The decoder's K*N view-slot queries cross-attend to
    the SAME M latent tokens in every block (self-attention alternates frame / global), so one noise sample describes one
    object for all views."""
    def __init__(self, K=12, N=256, C_in=384, d=512, depth=6, heads=8, C_lat=64, M=256, pool_depth=2):
        super().__init__()
        self.K, self.N, self.C_in, self.C_lat, self.n_lat = K, N, C_in, C_lat, M
        enc = lambda: nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0, activation="gelu", batch_first=True, norm_first=True)
        dec = lambda: nn.TransformerDecoderLayer(d, heads, 4 * d, dropout=0.0, activation="gelu", batch_first=True, norm_first=True)
        self.pos = nn.Parameter(torch.randn(1, K * N, d) * 0.02)
        self.e_in, self.e_blocks = nn.Linear(C_in, d), nn.ModuleList([enc() for _ in range(depth)])
        self.q, self.e_pool = nn.Parameter(torch.randn(1, M, d) * 0.02), nn.ModuleList([dec() for _ in range(pool_depth)])
        self.e_out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, C_lat))
        self.d_in, self.lpos = nn.Linear(C_lat, d), nn.Parameter(torch.randn(1, M, d) * 0.02)
        self.d_lat, self.d_blocks = nn.ModuleList([enc() for _ in range(pool_depth)]), nn.ModuleList([dec() for _ in range(depth)])
        self.d_out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, C_in))
        self.ang = nn.Sequential(nn.Linear(64, d), nn.SiLU(), nn.Linear(d, d))

    def encode(self, zv):  # [B, K, N, C_in] -> [B, M, C_lat] on the object sphere
        B = zv.shape[0]
        h = self.e_in(zv.flatten(1, 2) / math.sqrt(self.C_in)) + self.pos
        for i, b in enumerate(self.e_blocks):
            h = b(h.reshape(-1, self.N, h.shape[-1])).reshape(h.shape) if i % 2 == 0 else b(h)
        q = self.q.expand(B, -1, -1)
        for b in self.e_pool:
            q = b(q, h)
        return sph(self.e_out(q))

    def decode(self, z, a_deg):  # z [B, M, C_lat] -> [B, K, N, C_in] on SE2's per-view sphere
        B, d = z.shape[0], self.pos.shape[-1]
        f = torch.exp(-math.log(1e4) * torch.arange(32, device=z.device) / 32)
        t = a_deg[:, None] * f[None]
        ae = self.ang(torch.cat([t.sin(), t.cos()], 1))[:, None]
        lat = self.d_in(z) + self.lpos + ae
        for b in self.d_lat:
            lat = b(lat)
        h = self.pos.expand(B, -1, -1) + ae
        mem_f = lat.repeat_interleave(self.K, 0)  # frame blocks: each view reads the same latent
        for i, b in enumerate(self.d_blocks):
            h = b(h.reshape(B * self.K, self.N, d), mem_f).reshape(B, self.K * self.N, d) if i % 2 == 0 else b(h, lat)
        out = self.d_out(h).view(B, self.K, self.N, self.C_in)
        return sph(out.flatten(0, 1)).view_as(out)


def build_se3d(cfg, K=12):
    cfg = cfg or {}
    if cfg.get("arch", "grid") == "q":
        return Sphere3DQ(K=K, C_lat=cfg.get("c_lat", 64), M=cfg.get("n_query", 256))
    return Sphere3D(K=K, attn=cfg.get("attn", "alt"), n_harm=cfg.get("n_harm", 0) if cfg.get("arch") == "fourier" else 0,
                    d=cfg.get("d_model", 512), depth=cfg.get("depth", 6), heads=cfg.get("heads", 8), cond_dim=cfg.get("cond_dim", 0),
                    d_depth=cfg.get("d_depth", 0), inject=cfg.get("inject", False))


def init_grown(m, missing):
    """Decoder blocks that were not in the --init checkpoint start as identity (zero attention-out and MLP-out), so a grown
    model computes exactly what the smaller one did at step 0."""
    new = sorted({int(k.split(".")[1]) for k in missing if k.startswith("d_blocks.")})
    for i in new:
        b = m.d_blocks[i]
        for l in (b.self_attn.out_proj, b.linear2):
            nn.init.zeros_(l.weight); nn.init.zeros_(l.bias)
    return new


def load_se3d(path, key="ema"):
    """-> (model in eval mode on cuda, checkpoint dict); works for every SE3D checkpoint type (old ones = grid / alt)."""
    ck = torch.load(path, map_location="cuda", weights_only=False)
    m = build_se3d(ck.get("model_cfg"), K=len(ck.get("views", list(range(12))))).cuda().eval()
    m.load_state_dict(ck[key] if key in ck else ck.get("ema", ck.get("model")))
    return m, ck


class MVDisc(nn.Module):
    """Multi-view discriminator on K SE2 latents [B,K,N,C]: alternating frame / global attention (sees all views together,
    so it can spot views that disagree), mean + max pooling -> one logit per object."""
    def __init__(self, K=12, N=256, C_in=384, d=256, depth=4, heads=4):
        super().__init__()
        self.N, self.C_in = N, C_in
        blk = lambda: nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0, activation="gelu", batch_first=True, norm_first=True)
        self.inp, self.pos = nn.Linear(C_in, d), nn.Parameter(torch.randn(1, K * N, d) * 0.02)
        self.blocks, self.norm, self.head = nn.ModuleList([blk() for _ in range(depth)]), nn.LayerNorm(d), nn.Linear(2 * d, 1)

    def forward(self, zv):
        h = self.inp(zv.flatten(1, 2) / math.sqrt(self.C_in)) + self.pos
        for i, b in enumerate(self.blocks):
            h = b(h.reshape(-1, self.N, h.shape[-1])).reshape(h.shape) if i % 2 == 0 else b(h)
        h = self.norm(h)
        return self.head(torch.cat([h.mean(1), h.amax(1)], 1))[:, 0]


def obj_dir(o):
    return o if osp.isabs(o) else osp.join(OBJ_ROOT, o)


def load_views(d, views):  # -> [K,3,256,256] in [0,1] on white background (CPU)
    from PIL import Image
    ims = []
    for v in views:
        a = np.asarray(Image.open(osp.join(d, f"{v:02d}.png")).convert("RGBA")).astype(np.float32) / 255
        ims.append(a[..., :3] * a[..., 3:] + (1 - a[..., 3:]))
    return torch.from_numpy(np.stack(ims)).permute(0, 3, 1, 2).contiguous()


class Objects(torch.utils.data.Dataset):
    def __init__(self, dirs, views, ret_idx=False):
        self.dirs, self.views, self.ret_idx = dirs, views, ret_idx

    def __len__(self):
        return len(self.dirs)

    def __getitem__(self, i):
        x = load_views(self.dirs[i], self.views)
        return (x, i) if self.ret_idx else x


def selftest():
    for K in (8, 12):
        m = Sphere3D(K=K, depth=2, d=64, heads=4, attn="alt")
        zv = sph(torch.randn(2 * K, 256, 384)).view(2, K, 256, 384)
        h = torch.randn(2, K * 256, 64); h2 = h.clone(); h2[:, 256:] += 1.0  # change views 1.. only
        f0 = m.e_blocks[0](h.reshape(-1, 256, 64)).reshape(h.shape); f1 = m.e_blocks[0](h2.reshape(-1, 256, 64)).reshape(h.shape)
        assert torch.allclose(f0[:, :256], f1[:, :256], atol=1e-5)  # frame attention: view 0 does not see other views
        z3 = m.encode(zv)
        assert z3.shape == (2, K * 256, 48) and torch.allclose(z3.flatten(1).norm(dim=1), torch.full((2,), math.sqrt(K * 256 * 48)), rtol=1e-3)
        out = m.decode(z3, torch.tensor([0.0, 80.0]))
        assert out.shape == zv.shape and torch.allclose(out.flatten(2).norm(dim=2), torch.full((2, K), math.sqrt(256 * 384)), rtol=1e-3)
    mf = Sphere3D(K=12, d=64, heads=4, depth=2, attn="alt", n_harm=5)
    assert torch.allclose(mf.basis @ mf.basis.T, torch.eye(5), atol=1e-5)  # orthonormal harmonics
    zf = sph(torch.randn(2 * 12, 256, 384)).view(2, 12, 256, 384); lf = mf.encode(zf)
    assert lf.shape == (2, 5 * 256, 48) and mf.n_lat == 5 * 256 and torch.allclose(lf.flatten(1).norm(dim=1), torch.full((2,), math.sqrt(5 * 256 * 48)), rtol=1e-3)
    of = mf.decode(lf, torch.tensor([0.0, 85.0])); assert of.shape == zf.shape
    mq = Sphere3DQ(K=12, d=64, heads=4, depth=2, C_lat=16, M=32, pool_depth=1)
    zq = sph(torch.randn(2 * 12, 256, 384)).view(2, 12, 256, 384)
    lq = mq.encode(zq)
    assert lq.shape == (2, 32, 16) and torch.allclose(lq.flatten(1).norm(dim=1), torch.full((2,), math.sqrt(32 * 16)), rtol=1e-3)
    oq = mq.decode(lq, torch.tensor([0.0, 85.0]))
    assert oq.shape == zq.shape and torch.allclose(oq.flatten(2).norm(dim=2), torch.full((2, 12), math.sqrt(256 * 384)), rtol=1e-3)
    zq2 = zq.clone(); zq2[1] = sph(torch.randn(12, 256, 384)).view(12, 256, 384)  # object 1 changes -> object 0 latent must not
    assert torch.allclose(mq.encode(zq2)[0], lq[0], atol=1e-4)
    w = anchor_w(torch.tensor([0.0, 70.0, 90.0]))
    assert w[0] > 0.99 and abs(w[1] - 0.5) < 1e-6 and w[2] < 1e-6
    x = load_views(obj_dir("0_10005"), list(range(27, 39)))
    assert x.shape == (12, 3, 256, 256) and 0 <= x.min() and x.max() <= 1
    print("SELFTEST_OK params %.1fM (test size)" % (sum(p.numel() for p in m.parameters()) / 1e6))


def make_split(a, se2):
    """Test objects = the object nearest to each of n_test k-means centres of SE2 features (views 0 and 6)."""
    from torchvision.utils import save_image
    L = [obj_dir(l.strip()) for l in open(a.obj_list) if l.strip()]
    need = {"cameras.json"} | {f"{v:02d}.png" for v in range(40)}
    ok = [d for d in L if osp.isdir(d) and need <= set(os.listdir(d))]
    print(f"{len(L)} listed, {len(ok)} with cameras.json + all 40 views", flush=True)
    dl = torch.utils.data.DataLoader(Objects(ok, [0, 6]), batch_size=32, num_workers=a.workers)
    feats = []
    with torch.no_grad():
        for x in dl:
            z = se2.encode(x.flatten(0, 1).cuda() * 2 - 1).view(x.shape[0], 2, 256, 384)
            feats.append(torch.cat([z.mean(2), z.std(2)], 2).flatten(1).cpu())
    X = F.normalize(torch.cat(feats).cuda(), dim=1)
    g = torch.Generator(device="cuda").manual_seed(0)
    C = X[torch.randperm(len(X), device="cuda", generator=g)[: a.n_test]].clone()
    for _ in range(50):  # k-means (cosine)
        lab = (X @ C.T).argmax(1)
        for k in range(a.n_test):
            if (lab == k).any():
                C[k] = F.normalize(X[lab == k].mean(0), dim=0)
    test_i, taken = [], set()
    for k in range(a.n_test):  # nearest unused object to each centre
        for i in (X @ C[k]).argsort(descending=True).tolist():
            if i not in taken:
                taken.add(i); test_i.append(i); break
    test = sorted(ok[i] for i in test_i)
    train = [d for i, d in enumerate(ok) if i not in taken]
    assert len(test) == a.n_test and not set(test) & set(train)
    json.dump({"test": test, "train": train, "note": f"{len(ok)} usable objects; test = nearest object to each of {a.n_test} k-means centres of SE2 features"},
              open(a.make_split, "w"), indent=0)
    sheet = torch.stack([load_views(d, [0])[0] for d in test])
    save_image(F.interpolate(sheet, size=96, mode="area"), a.make_split.replace(".json", "_test_sheet.jpg"), nrow=25, padding=1, pad_value=1)
    print(f"SPLIT_OK train {len(train)} test {len(test)} -> {a.make_split}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--objects", nargs="+", default=["0_10005"])
    p.add_argument("--split", default=None)
    p.add_argument("--make_split", default=None)
    p.add_argument("--obj_list", default="/fs/nexus-scratch/vinayakg/se3d/data/objaverse_list.txt")
    p.add_argument("--n_test", type=int, default=250)
    p.add_argument("--views", default=",".join(map(str, RING)), help="G-Objaverse view ids; low ring = 27..38 (every 30 deg, elev -5..4)")
    p.add_argument("--steps", type=int, default=5000)
    p.add_argument("--batch", type=int, default=4, help="objects per GPU")
    p.add_argument("--img_views", type=int, default=2, help="views per sample decoded by SE2 for the image loss")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--min_lr", type=float, default=1e-4, help="cosine floor; = lr keeps it constant")
    p.add_argument("--warmup", type=int, default=200)
    p.add_argument("--ema", type=float, default=0.0, help="EMA decay (SE: 0.99985); 0 = evaluate the raw weights")
    p.add_argument("--lat_con", type=float, default=0.1)
    p.add_argument("--eval_every", type=int, default=500)
    p.add_argument("--eval_limit", type=int, default=0, help="test objects scored per eval (0 = all)")
    p.add_argument("--n_train_eval", type=int, default=100)
    p.add_argument("--n_samples", type=int, default=8)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--out", default=None)
    p.add_argument("--ckpt", default=None)
    p.add_argument("--attn", default="global", choices=["global", "alt"], help="alt = VGGT-style alternating frame / global attention")
    p.add_argument("--arch", default="grid", choices=["grid", "q", "fourier"], help="q = view-free object latent; fourier = --n_harm azimuthal harmonics of the slot latents")
    p.add_argument("--n_harm", type=int, default=5)
    p.add_argument("--n_query", type=int, default=256)
    p.add_argument("--c_lat", type=int, default=64)
    p.add_argument("--selftest", action="store_true")
    p.add_argument("--init", default=None, help="start weights (EMA of an earlier run) for a fine-tune")
    p.add_argument("--gan_w", type=float, default=0.0, help="adversarial weight on generations (0 = off)")
    p.add_argument("--gan_start", type=int, default=500, help="steps of discriminator-only warm-up")
    p.add_argument("--gan_batch", type=int, default=4, help="generated objects per GPU per step")
    p.add_argument("--gan_chain_p", type=float, default=0.5, help="share of fakes made by one low-angle loop step")
    p.add_argument("--d_lr", type=float, default=1e-4)
    p.add_argument("--r1", type=float, default=0.1, help="R1 penalty on real samples")
    p.add_argument("--save_every", type=int, default=0, help="also keep step-tagged EMA copies next to --ckpt")
    p.add_argument("--d_model", type=int, default=512)
    p.add_argument("--depth", type=int, default=6)
    p.add_argument("--d_depth", type=int, default=0, help="decoder depth if different from --depth (grow from --init: new blocks start as identity)")
    p.add_argument("--inject", action="store_true", help="add the angle + caption embedding before every decoder block (zero-init)")
    p.add_argument("--decoder_ckpt", default=None, help="fine-tuned SE2 decoder used by the image loss (se3d/train/ft_decoder_obj.py)")
    p.add_argument("--heads", type=int, default=8)
    p.add_argument("--cond", default=None, help="npz: names (object dir basenames) + emb [N, D] text embeddings -> conditional decoder")
    p.add_argument("--cond_drop", type=float, default=0.1, help="share of training samples with the null condition (CFG)")
    p.add_argument("--train_list", default=None, help="extra training objects: text file of object dirs (added to split train)")
    p.add_argument("--anchor_c", type=float, default=70.0, help="cut-off angle between the reconstruction losses and the latent consistency loss")
    p.add_argument("--train_rho", type=float, default=0.0, help="view-slot latents: tied training noise (rho * shared slot noise + sqrt(1-rho^2) * own)")
    a = p.parse_args()
    if a.selftest:
        return selftest()
    from torchvision.utils import save_image
    from se3d.eval.metrics import _lpips_net, lpips, psnr
    from se3d.se2.wrapper import SE2

    ws, rank = int(os.environ.get("WORLD_SIZE", 1)), int(os.environ.get("RANK", 0))
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
    if ws > 1:
        dist.init_process_group("nccl", timeout=datetime.timedelta(minutes=60))
    se2 = SE2("large-fdlite-256", decoder_ckpt=a.decoder_ckpt)
    if a.make_split:
        return make_split(a, se2)
    views = [int(v) for v in a.views.split(",")]; K = len(views)
    if a.split:
        S = json.load(open(a.split)); train, test = S["train"], S["test"]
        if a.train_list:  # more objects (e.g. the big low-ring download); the split's test objects stay held out
            seen = set(train) | set(test)
            train = train + [l.strip() for l in open(a.train_list) if l.strip() and l.strip() not in seen]
    else:
        train = test = [obj_dir(o) for o in a.objects]
    test_eval = test[: a.eval_limit] if a.eval_limit else test
    train_eval = train[:: max(1, len(train) // a.n_train_eval)][: a.n_train_eval]
    lp = _lpips_net("vgg", "cuda")
    dec = lambda zv: se2.to01(se2.decode(zv, None, 0.0))  # frozen SE2 decoder, angle 0
    dec_all = lambda zv: torch.cat([dec(zv[i:i + 8]) for i in range(0, len(zv), 8)])

    @torch.no_grad()
    def enc(x):  # [B,K,3,H,W] in [0,1] -> SE2 latents [B,K,256,384]
        return se2.encode(x.flatten(0, 1) * 2 - 1).float().view(x.shape[0], x.shape[1], 256, 384)

    torch.manual_seed(0)  # same init on every rank
    cond_tab = cond_ok = None
    if a.cond:  # text embeddings per object (rows matched by object dir basename); objects without one train with the null
        cz = np.load(a.cond); row = {n: i for i, n in enumerate(cz["names"])}
        E = torch.from_numpy(cz["emb"]).float()
        idx = torch.tensor([row.get(osp.basename(d.rstrip("/")), -1) for d in train])
        cond_ok = idx >= 0
        cond_tab = torch.zeros(len(train), E.shape[1]); cond_tab[cond_ok] = E[idx[cond_ok]]
        if rank == 0:
            print(f"cond: {int(cond_ok.sum())}/{len(train)} training objects have a text embedding (dim {E.shape[1]})", flush=True)
    mcfg = {"arch": a.arch, "attn": a.attn, "n_query": a.n_query, "c_lat": a.c_lat, "n_harm": a.n_harm, "d_model": a.d_model,
            "depth": a.depth, "heads": a.heads, "d_depth": a.d_depth, "inject": a.inject, "cond_dim": 0 if cond_tab is None else cond_tab.shape[1]}
    m = build_se3d(mcfg, K=K).cuda()
    if a.init:
        ik = torch.load(a.init, map_location="cuda", weights_only=False)
        r = m.load_state_dict(ik["ema"] if "ema" in ik else ik["model"], strict=a.arch != "fourier" and cond_tab is None and not a.d_depth and not a.inject)  # new: basis / cond / grown
        new = init_grown(m, r.missing_keys) if r is not None else []
        if rank == 0 and (new or a.inject):
            print(f"grown: new identity decoder blocks {new}; inject {a.inject}; missing {len(r.missing_keys)} keys", flush=True)
    ema = copy.deepcopy(m).requires_grad_(False)
    opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=0.0, betas=(0.9, 0.99))
    disc = dopt = None
    if a.gan_w > 0:
        torch.manual_seed(1)
        disc = MVDisc(K=K).cuda()
        dopt = torch.optim.Adam(disc.parameters(), lr=a.d_lr, betas=(0.5, 0.9))
    lr_at = lambda s: a.lr * (s + 1) / a.warmup if s < a.warmup else \
        a.min_lr + 0.5 * (a.lr - a.min_lr) * (1 + math.cos(math.pi * (s - a.warmup) / max(1, a.steps - a.warmup)))
    start, hist, best = 0, [], -1.0
    if a.ckpt and osp.exists(a.ckpt):
        ck = torch.load(a.ckpt, map_location="cuda")
        if "model" in ck:  # a full training state (old overfit files hold only weights and are ignored)
            m.load_state_dict(ck["model"]); ema.load_state_dict(ck["ema"]); opt.load_state_dict(ck["opt"])
            if disc is not None and "disc" in ck:
                disc.load_state_dict(ck["disc"]); dopt.load_state_dict(ck["dopt"])
            start, hist, best = ck["step"], ck["hist"], ck.get("best", -1.0)
            if rank == 0:
                print(f"RESUMED from {a.ckpt} at step {start}", flush=True)
    if rank == 0:
        os.makedirs(a.out, exist_ok=True)
        print(f"views {views} train {len(train)} test {len(test)} (scored {len(test_eval)}) world {ws} batch/GPU {a.batch} "
              f"params {sum(q.numel() for q in m.parameters()) / 1e6:.1f}M", flush=True)
    ds = Objects(train, views, ret_idx=cond_tab is not None)
    g = torch.Generator(); g.manual_seed(1000 + rank + 7919 * start)  # new draw order after a resume
    dl = iter(torch.utils.data.DataLoader(ds, batch_size=a.batch, num_workers=a.workers, pin_memory=True, drop_last=True,
                                          sampler=torch.utils.data.RandomSampler(ds, replacement=True, num_samples=10 ** 9, generator=g)))
    se2_ref = {}

    @torch.no_grad()
    def score(net, dirs, name, n_grid):  # encode -> decode at a=0, mean PSNR / LPIPS over all views of all objects
        ps, ls, rp, rl, rows = [], [], [], [], []
        for i, d in enumerate(dirs):
            x = load_views(d, views).cuda(); zt = enc(x[None])[0]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                rec = net.decode(net.encode(zt[None]), torch.zeros(1, device="cuda")).float()[0]
            xr = dec_all(rec); ps.append(psnr(xr, x).mean().item()); ls.append(lpips(xr, x).mean().item())
            if name not in se2_ref or i < n_grid:
                xs = dec_all(zt); rp.append(psnr(xs, x).mean().item()); rl.append(lpips(xs, x).mean().item())
                if i < n_grid:
                    rows += [x, xs, xr]
        if name not in se2_ref:
            se2_ref[name] = {"psnr": float(np.mean(rp)), "lpips": float(np.mean(rl))}
        return {"psnr": float(np.mean(ps)), "lpips": float(np.mean(ls)), "se2_redraw": se2_ref[name], "n": len(dirs)}, rows

    @torch.no_grad()
    def evaluate(step):
        net = ema if a.ema > 0 else m
        net.eval(); res = {}
        res["test recon"], rows = score(net, test_eval, "test", 4)
        if a.split:
            res["train recon"], _ = score(net, train_eval, "train", 0)
        g2 = torch.Generator(device="cuda").manual_seed(0)  # same noise every eval
        with torch.autocast("cuda", dtype=torch.bfloat16):
            zs = sph(torch.randn(a.n_samples, net.n_lat, net.C_lat, device="cuda", generator=g2))
            gen = net.decode(zs, torch.full((a.n_samples,), 85.0, device="cuda")).float()
            for _ in range(3):  # SE sampling loop: re-encode, rotate toward new noise by 85, decode
                zz = net.encode(gen); e = sph(torch.randn(zz.shape, device="cuda", generator=g2)); t = math.radians(85)
                gen = net.decode(math.cos(t) * zz + math.sin(t) * e, torch.full((a.n_samples,), 85.0, device="cuda")).float()
        rows += [dec_all(s) for s in gen]
        save_image(torch.cat(rows), osp.join(a.out, f"grid_{step:06d}.jpg"), nrow=K, padding=2, pad_value=1)
        net.train()
        return res

    def save(step):
        ck = {"model": m.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(), "step": step, "hist": hist, "best": best,
              "args": vars(a), "views": views, "model_cfg": mcfg}
        if disc is not None:
            ck.update({"disc": disc.state_dict(), "dopt": dopt.state_dict()})
        torch.save(ck, a.ckpt + ".tmp"); os.replace(a.ckpt + ".tmp", a.ckpt)
        if a.save_every and step % a.save_every == 0:
            torch.save({"ema": ema.state_dict(), "step": step, "views": views, "model_cfg": mcfg}, a.ckpt.replace(".pt", f"_ema_s{step}.pt"))

    t0 = time.time()
    for step in range(start, a.steps + 1):
        if (step % a.eval_every == 0 or step == a.steps) and not (step == start and start > 0):
            if rank == 0:
                r = evaluate(step); hist.append({"step": step, **r})
                print("EVAL", step, json.dumps(r), flush=True)
                json.dump(hist, open(osp.join(a.out, "history.json"), "w"), indent=1)
                if a.ckpt:
                    if r["test recon"]["psnr"] > best:
                        best = r["test recon"]["psnr"]
                        torch.save({"ema" if a.ema > 0 else "model": (ema if a.ema > 0 else m).state_dict(), "step": step, "views": views, "model_cfg": mcfg},
                                   a.ckpt.replace(".pt", "_best.pt"))
                    save(step)
            if ws > 1:
                dist.barrier()
        if step == a.steps:
            break
        xt = next(dl)
        c_in = None
        if cond_tab is not None:
            xt, oi = xt
            drop = (torch.rand(len(oi)) < a.cond_drop) | ~cond_ok[oi]
            c_in = torch.where(drop[:, None].cuda(), m.null.expand(len(oi), -1), cond_tab[oi].cuda())
        xt = xt.cuda(non_blocking=True)  # [B,K,3,H,W]
        zt = enc(xt)
        B = xt.shape[0]
        ad = torch.rand(B, device="cuda") * 90.0
        ad[0] = 0.0  # SE includes the identity angle
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z3 = m.encode(zt)
            e = torch.randn_like(z3.float())
            if a.train_rho > 0 and a.arch == "grid":  # same correlation structure as real slot latents
                e = a.train_rho * torch.randn(B, 256, e.shape[-1], device="cuda").repeat(1, e.shape[1] // 256, 1) + math.sqrt(1 - a.train_rho ** 2) * e
            e = sph(e)
            ar = torch.deg2rad(ad)[:, None, None]
            zn = torch.cos(ar) * z3.float() + torch.sin(ar) * e
            pred = m.decode(zn, ad, c_in).float()  # [B,K,256,384]
            w = anchor_w(ad, a.anchor_c)
            l_lat = ((pred - zt).abs().mean(dim=(1, 2, 3)) * w).sum() / w.sum().clamp_min(1e-6)  # SE2 latents have RMS 1 per entry
            vi = torch.stack([torch.randperm(K, device="cuda")[:a.img_views] for _ in range(B)])
            pv = torch.stack([pred[b, vi[b]] for b in range(B)]).flatten(0, 1)
            xv = torch.stack([xt[b, vi[b]] for b in range(B)]).flatten(0, 1)
            xh = se2.decode(pv, None, 0.0).float() * 0.5 + 0.5
            wi = w.repeat_interleave(a.img_views)
            l_img = (((xh - xv).abs().mean(dim=(1, 2, 3)) + lp(xh * 2 - 1, xv * 2 - 1).flatten()) * wi).sum() / wi.sum().clamp_min(1e-6)
            v = m.encode(pred)
            l_con = ((1 - F.cosine_similarity(v.flatten(1).float(), z3.flatten(1).float().detach(), dim=1)) * (1 - w)).sum() / (1 - w).sum().clamp_min(1e-6)
            loss = l_lat + l_img + a.lat_con * l_con
            l_g = torch.zeros((), device="cuda")
            if disc is not None:  # fakes from the sampler path: pure noise at 85 deg, or one low-angle loop step
                Bf = a.gan_batch
                e0 = sph(torch.randn(Bf, m.n_lat, m.C_lat, device="cuda"))
                gctx = torch.no_grad() if step < a.gan_start else contextlib.nullcontext()  # warm-up: discriminator only
                gctx.__enter__()
                if torch.rand(()).item() < a.gan_chain_p:
                    with torch.no_grad():
                        zz = m.encode(m.decode(e0, torch.full((Bf,), 85.0, device="cuda"))).float()
                    a2 = torch.rand(Bf, device="cuda") * 25 + 40
                    r2 = torch.deg2rad(a2)[:, None, None]
                    fake = m.decode(torch.cos(r2) * zz + torch.sin(r2) * sph(torch.randn_like(zz)), a2).float()
                else:
                    fake = m.decode(e0, torch.full((Bf,), 85.0, device="cuda")).float()
                gctx.__exit__(None, None, None)
                if step >= a.gan_start:
                    for q in disc.parameters():
                        q.requires_grad_(False)
                    l_g = -disc(fake).float().mean()
                    for q in disc.parameters():
                        q.requires_grad_(True)
                    loss = loss + a.gan_w * l_g
        for pg in opt.param_groups:
            pg["lr"] = lr_at(step)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if ws > 1:  # average gradients over GPUs (same init + same averaged grads = same weights on every rank)
            for q in m.parameters():
                dist.all_reduce(q.grad, op=dist.ReduceOp.AVG)
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        l_d = torch.zeros(())
        if disc is not None:
            real = zt[: a.gan_batch].detach().float().requires_grad_(a.r1 > 0)
            from torch.nn.attention import SDPBackend, sdpa_kernel
            with sdpa_kernel(SDPBackend.MATH):  # R1 needs a double backward; only the math attention kernel has one
                dr = disc(real)
            df = disc(fake.detach().float())
            l_d = F.relu(1 - dr).mean() + F.relu(1 + df).mean()
            if a.r1 > 0:
                gr = torch.autograd.grad(dr.sum(), real, create_graph=True)[0]
                l_d = l_d + 0.5 * a.r1 * gr.pow(2).flatten(1).sum(1).mean()
            dopt.zero_grad(set_to_none=True)
            l_d.backward()
            if ws > 1:
                for q in disc.parameters():
                    dist.all_reduce(q.grad, op=dist.ReduceOp.AVG)
            torch.nn.utils.clip_grad_norm_(disc.parameters(), 1.0)
            dopt.step()
        with torch.no_grad():
            d = min(a.ema, (1 + step) / (10 + step))
            torch._foreach_lerp_(list(ema.parameters()), list(m.parameters()), 1 - d)
        if step % 100 == 0 and rank == 0:
            print(f"step {step} loss {loss.item():.4f} lat {l_lat.item():.4f} img {l_img.item():.4f} con {l_con.item():.4f} "
                  f"lr {lr_at(step):.2e} g {l_g.item():.3f} d {l_d.item():.3f} mem {torch.cuda.max_memory_allocated() / 2 ** 30:.1f}G {time.time() - t0:.0f}s", flush=True)
    if rank == 0:
        print("R5_DONE", flush=True)
    if ws > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
