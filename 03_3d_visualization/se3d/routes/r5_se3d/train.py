"""
Train SE3D (the object-level sphere encoder) with the Sphere Encoder recipe.

For every training object: the 12 ring views -> frozen SE2 encoder -> view latents zt [B, 12, 256, 384] ->
SE3D encoder -> object latent z3. A random noise angle a ~ U[0, 90] deg (a = 0 for the first object of each batch)
rotates z3 toward random noise e:  zn = cos(a) z3 + sin(a) e.  The decoder must return the true view latents:

    w(a) = sigmoid(-(a - 70) / 1.25)                          (reconstruction for small a, consistency for large a)
    loss = w * [ L1(view latents) + L1 + LPIPS(SE2-decoded images of 2 random views) ]
         + (1 - w) * lat_con * (1 - cos(E3(decoded views), z3))

With --cond the decoder also reads a caption embedding (CLIP text, one row per object in the npz); a share
--cond_drop of the samples uses the learned null embedding, which enables classifier-free guidance at sampling time.

Command lines (run from <repo>/03_3d_visualization; multi-GPU with torchrun, single GPU with python -m):
    # base model (no caption) on the ~10K-object split
    torchrun --standalone --nproc_per_node=4 -m se3d.routes.r5_se3d.train --attn alt --split split_250.json \
        --views 27,28,29,30,31,32,33,34,35,36,37,38 --batch 8 --steps 100000 --lr 1e-4 --min_lr 1e-5 --warmup 1000 \
        --ema 0.99985 --out <out_dir> --ckpt <ckpt.pt>
    # best caption model (Fourier latent + per-block caption injection), fine-tuned from the base model
    torchrun --standalone --nproc_per_node=4 -m se3d.routes.r5_se3d.train --arch fourier --n_harm 5 --cond cond_clipL.npz \
        --cond_drop 0.1 --inject --train_list <objects.txt> --attn alt --split split_2000.json --views 27,...,38 --batch 8 \
        --steps 60000 --lr 1e-4 --min_lr 1e-5 --warmup 500 --ema 0.9998 --save_every 10000 --init <base_ema.pt> \
        --out <out_dir> --ckpt <ckpt.pt>
    # build a train/test split from an object list (k-means on SE2 features)
    python -m se3d.routes.r5_se3d.train --make_split split.json --obj_list <objects.txt> --n_test 250

Outputs: --ckpt holds model + EMA + optimizer + step (a restarted job resumes from it); <ckpt>_best.pt and, with
--save_every, <ckpt>_ema_s<step>.pt; <out>/history.json and <out>/grid_<step>.jpg (reconstructions + samples).
Multi-GPU: gradients are averaged over ranks by hand (same init + same averaged grads = same weights everywhere);
rank 0 evaluates and saves. Log markers: "step ..." every 100 steps, "EVAL ..." at every evaluation, "R5_DONE" at the end.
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
import torch.nn.functional as F

from se3d.routes.r5_se3d.data import RING, Objects, load_views, make_split, merge_train_list, obj_dir
from se3d.routes.r5_se3d.model import MVDisc, anchor_w, build_se3d, init_grown, sph


def lr_at(step, lr, min_lr, warmup, steps):
    """Learning rate at `step`: linear warm-up to lr over `warmup` steps, then cosine decay to min_lr at `steps`."""
    if step < warmup:
        return lr * (step + 1) / warmup
    return min_lr + 0.5 * (lr - min_lr) * (1 + math.cos(math.pi * (step - warmup) / max(1, steps - warmup)))


def rotate_toward(z, e, a_deg):
    """Rotate latents z [B, L, C] toward noise e (same shape) by per-sample angles a_deg [B] (degrees):
    cos(a) z + sin(a) e. With z and e on the same sphere and orthogonal, the result stays on that sphere."""
    ar = torch.deg2rad(a_deg)[:, None, None]
    return torch.cos(ar) * z + torch.sin(ar) * e


def build_cond_table(train_dirs, names, emb):
    """Caption embedding table for the training objects.

    names: object folder basenames of the npz rows; emb [R, D]. Returns (table [len(train_dirs), D] float,
    ok [len(train_dirs)] bool). Objects without a caption get a zero row and ok = False (they always train with the
    null embedding)."""
    row = {n: i for i, n in enumerate(names)}
    E = torch.as_tensor(np.asarray(emb)).float()
    idx = torch.tensor([row.get(osp.basename(d.rstrip("/")), -1) for d in train_dirs])
    ok = idx >= 0
    tab = torch.zeros(len(train_dirs), E.shape[1])
    tab[ok] = E[idx[ok]]
    return tab, ok


def ema_decay(step, ema):
    """EMA decay at `step`: min(ema, (1 + step) / (10 + step)), so the average warms up quickly at the start."""
    return min(ema, (1 + step) / (10 + step))


def parse_args(argv=None):
    """Command-line options of the SE3D trainer (argv=None reads sys.argv)."""
    p = argparse.ArgumentParser(description="Train SE3D (see the module docstring).")
    p.add_argument("--objects", nargs="+", default=["0_10005"], help="overfit mode: object names (test = the same objects)")
    p.add_argument("--split", default=None, help="split json {train, test}: train on train, evaluate on held-out test objects")
    p.add_argument("--make_split", default=None, help="write a new split json from --obj_list and exit")
    p.add_argument("--obj_list", default="/fs/nexus-scratch/vinayakg/se3d/data/objaverse_list.txt")
    p.add_argument("--n_test", type=int, default=250)
    p.add_argument("--views", default=",".join(map(str, RING)), help="G-Objaverse view ids; low ring = 27..38 (every 30 deg)")
    p.add_argument("--steps", type=int, default=5000)
    p.add_argument("--batch", type=int, default=4, help="objects per GPU")
    p.add_argument("--img_views", type=int, default=2, help="views per sample decoded by SE2 for the image loss")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--min_lr", type=float, default=1e-4, help="cosine floor; = lr keeps it constant")
    p.add_argument("--warmup", type=int, default=200)
    p.add_argument("--ema", type=float, default=0.0, help="EMA decay (SE: 0.99985); 0 = evaluate the raw weights")
    p.add_argument("--lat_con", type=float, default=0.1, help="weight of the latent-consistency loss")
    p.add_argument("--eval_every", type=int, default=500)
    p.add_argument("--eval_limit", type=int, default=0, help="test objects scored per eval (0 = all)")
    p.add_argument("--n_train_eval", type=int, default=100)
    p.add_argument("--n_samples", type=int, default=8, help="generated samples shown in each eval grid")
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--out", default=None)
    p.add_argument("--ckpt", default=None)
    p.add_argument("--attn", default="global", choices=["global", "alt"], help="alt = VGGT-style alternating frame / global attention")
    p.add_argument("--arch", default="grid", choices=["grid", "q", "fourier"], help="fourier = --n_harm azimuthal harmonics (best); q = ablation")
    p.add_argument("--n_harm", type=int, default=5)
    p.add_argument("--n_query", type=int, default=256, help="ablation --arch q only")
    p.add_argument("--c_lat", type=int, default=64, help="ablation --arch q only")
    p.add_argument("--init", default=None, help="start weights (EMA of an earlier run) for a fine-tune")
    p.add_argument("--gan_w", type=float, default=0.0, help="ablation: adversarial weight on generations (0 = off)")
    p.add_argument("--gan_start", type=int, default=500, help="ablation: steps of discriminator-only warm-up")
    p.add_argument("--gan_batch", type=int, default=4, help="ablation: generated objects per GPU per step")
    p.add_argument("--gan_chain_p", type=float, default=0.5, help="ablation: share of fakes made by one low-angle loop step")
    p.add_argument("--d_lr", type=float, default=1e-4, help="ablation: discriminator learning rate")
    p.add_argument("--r1", type=float, default=0.1, help="ablation: R1 penalty on real samples")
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
    p.add_argument("--train_rho", type=float, default=0.0, help="ablation (view-slot latents): tied training noise")
    return p.parse_args(argv)


def main(argv=None):
    """Train SE3D end to end: load objects and captions, build the model, run the training loop, evaluate and save."""
    a = parse_args(argv)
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

    # ---- objects ----
    views = [int(v) for v in a.views.split(",")]; K = len(views)
    if a.split:
        S = json.load(open(a.split)); train, test = S["train"], S["test"]
        if a.train_list:  # more objects (e.g. the large download); the split's test objects stay held out
            train = merge_train_list(train, test, [l.strip() for l in open(a.train_list)])
    else:
        train = test = [obj_dir(o) for o in a.objects]
    test_eval = test[: a.eval_limit] if a.eval_limit else test
    train_eval = train[:: max(1, len(train) // a.n_train_eval)][: a.n_train_eval]
    lp = _lpips_net("vgg", "cuda")
    dec = lambda zv: se2.to01(se2.decode(zv, None, 0.0))  # SE2 decoder at angle 0
    dec_all = lambda zv: torch.cat([dec(zv[i:i + 8]) for i in range(0, len(zv), 8)])

    @torch.no_grad()
    def enc(x):  # [B, K, 3, H, W] in [0, 1] -> SE2 latents [B, K, 256, 384]
        """Frozen SE2 encoder for a batch of objects: [B, K, 3, H, W] in [0, 1] -> view latents [B, K, 256, 384]."""
        return se2.encode(x.flatten(0, 1) * 2 - 1).float().view(x.shape[0], x.shape[1], 256, 384)

    # ---- model, captions, optimiser ----
    torch.manual_seed(0)  # same init on every rank
    cond_tab = cond_ok = None
    if a.cond:  # text embeddings per object (rows matched by object dir basename)
        cz = np.load(a.cond)
        cond_tab, cond_ok = build_cond_table(train, cz["names"], cz["emb"])
        if rank == 0:
            print(f"cond: {int(cond_ok.sum())}/{len(train)} training objects have a text embedding (dim {cond_tab.shape[1]})", flush=True)
    mcfg = {"arch": a.arch, "attn": a.attn, "n_query": a.n_query, "c_lat": a.c_lat, "n_harm": a.n_harm, "d_model": a.d_model,
            "depth": a.depth, "heads": a.heads, "d_depth": a.d_depth, "inject": a.inject, "cond_dim": 0 if cond_tab is None else cond_tab.shape[1]}
    m = build_se3d(mcfg, K=K).cuda()
    if a.init:  # fine-tune: new parameters (basis, caption MLP, injection, grown blocks) are allowed to be missing
        ik = torch.load(a.init, map_location="cuda", weights_only=False)
        r = m.load_state_dict(ik["ema"] if "ema" in ik else ik["model"], strict=a.arch != "fourier" and cond_tab is None and not a.d_depth and not a.inject)
        new = init_grown(m, r.missing_keys) if r is not None else []
        if rank == 0 and (new or a.inject):
            print(f"grown: new identity decoder blocks {new}; inject {a.inject}; missing {len(r.missing_keys)} keys", flush=True)
    ema = copy.deepcopy(m).requires_grad_(False)
    opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=0.0, betas=(0.9, 0.99))
    disc = dopt = None
    if a.gan_w > 0:  # ablation
        torch.manual_seed(1)
        disc = MVDisc(K=K).cuda()
        dopt = torch.optim.Adam(disc.parameters(), lr=a.d_lr, betas=(0.5, 0.9))
    start, hist, best = 0, [], -1.0
    if a.ckpt and osp.exists(a.ckpt):  # resume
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

    # ---- evaluation (rank 0) ----
    @torch.no_grad()
    def score(net, dirs, name, n_grid):  # encode -> decode at a = 0; mean PSNR / LPIPS over all views of all objects
        """Reconstruction test: encode -> decode at angle 0 for every object in dirs; mean PSNR / LPIPS over all views.
        Also returns image rows (true, SE2 re-draw, ours) of the first n_grid objects for the grid image."""
        ps, ls, rp, rl, rows = [], [], [], [], []
        for i, d in enumerate(dirs):
            x = load_views(d, views).cuda(); zt = enc(x[None])[0]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                rec = net.decode(net.encode(zt[None]), torch.zeros(1, device="cuda")).float()[0]
            xr = dec_all(rec); ps.append(psnr(xr, x).mean().item()); ls.append(lpips(xr, x).mean().item())
            if name not in se2_ref or i < n_grid:  # SE2 re-draw of the true views = reference ceiling
                xs = dec_all(zt); rp.append(psnr(xs, x).mean().item()); rl.append(lpips(xs, x).mean().item())
                if i < n_grid:
                    rows += [x, xs, xr]
        if name not in se2_ref:
            se2_ref[name] = {"psnr": float(np.mean(rp)), "lpips": float(np.mean(rl))}
        return {"psnr": float(np.mean(ps)), "lpips": float(np.mean(ls)), "se2_redraw": se2_ref[name], "n": len(dirs)}, rows

    @torch.no_grad()
    def evaluate(step):
        """Evaluate the EMA (or raw) weights: test (and train) reconstruction, plus a grid of samples from fixed noise."""
        net = ema if a.ema > 0 else m
        net.eval(); res = {}
        res["test recon"], rows = score(net, test_eval, "test", 4)
        if a.split:
            res["train recon"], _ = score(net, train_eval, "train", 0)
        g2 = torch.Generator(device="cuda").manual_seed(0)  # same noise every eval
        with torch.autocast("cuda", dtype=torch.bfloat16):
            zs = sph(torch.randn(a.n_samples, net.n_lat, net.C_lat, device="cuda", generator=g2))
            gen = net.decode(zs, torch.full((a.n_samples,), 85.0, device="cuda")).float()
            for _ in range(3):  # SE sampling loop: re-encode, rotate toward new noise by 85 deg, decode
                zz = net.encode(gen); e = sph(torch.randn(zz.shape, device="cuda", generator=g2)); t = math.radians(85)
                gen = net.decode(math.cos(t) * zz + math.sin(t) * e, torch.full((a.n_samples,), 85.0, device="cuda")).float()
        rows += [dec_all(s) for s in gen]
        save_image(torch.cat(rows), osp.join(a.out, f"grid_{step:06d}.jpg"), nrow=K, padding=2, pad_value=1)
        net.train()
        return res

    def save(step):
        """Write the full training state to --ckpt (via a temp file, so a crash never leaves a broken file)."""
        ck = {"model": m.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(), "step": step, "hist": hist, "best": best,
              "args": vars(a), "views": views, "model_cfg": mcfg}
        if disc is not None:
            ck.update({"disc": disc.state_dict(), "dopt": dopt.state_dict()})
        torch.save(ck, a.ckpt + ".tmp"); os.replace(a.ckpt + ".tmp", a.ckpt)
        if a.save_every and step % a.save_every == 0:
            torch.save({"ema": ema.state_dict(), "step": step, "views": views, "model_cfg": mcfg}, a.ckpt.replace(".pt", f"_ema_s{step}.pt"))

    # ---- training loop ----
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
        # 1) next batch of objects -> frozen SE2 view latents zt [B, K, 256, 384]
        xt = next(dl)
        c_in = None
        if cond_tab is not None:  # caption per object; dropped to the null embedding with prob --cond_drop
            xt, oi = xt
            drop = (torch.rand(len(oi)) < a.cond_drop) | ~cond_ok[oi]
            c_in = torch.where(drop[:, None].cuda(), m.null.expand(len(oi), -1), cond_tab[oi].cuda())
        xt = xt.cuda(non_blocking=True)  # [B, K, 3, H, W]
        zt = enc(xt)
        B = xt.shape[0]
        # 2) one noise angle per object, a ~ U[0, 90] deg. Small a = reconstruction, large a = generation from noise
        ad = torch.rand(B, device="cuda") * 90.0
        ad[0] = 0.0  # SE includes the identity angle
        with torch.autocast("cuda", dtype=torch.bfloat16):
            # 3) encode the K view latents to one object latent, rotate it toward random noise by a, decode at the same a
            z3 = m.encode(zt)
            e = torch.randn_like(z3.float())
            if a.train_rho > 0 and a.arch == "grid":  # ablation: tied noise across view slots
                e = a.train_rho * torch.randn(B, 256, e.shape[-1], device="cuda").repeat(1, e.shape[1] // 256, 1) + math.sqrt(1 - a.train_rho ** 2) * e
            e = sph(e)
            zn = rotate_toward(z3.float(), e, ad)
            pred = m.decode(zn, ad, c_in).float()  # [B, K, 256, 384]
            # 4) losses. w ~ 1 below the cut-off angle (reconstruction losses), w ~ 0 above it (latent consistency)
            w = anchor_w(ad, a.anchor_c)
            l_lat = ((pred - zt).abs().mean(dim=(1, 2, 3)) * w).sum() / w.sum().clamp_min(1e-6)  # SE2 latents have RMS 1 per entry
            # image loss on only --img_views random views per object: decoding all K views with SE2 costs too much memory
            vi = torch.stack([torch.randperm(K, device="cuda")[:a.img_views] for _ in range(B)])  # views for the image loss
            pv = torch.stack([pred[b, vi[b]] for b in range(B)]).flatten(0, 1)
            xv = torch.stack([xt[b, vi[b]] for b in range(B)]).flatten(0, 1)
            xh = se2.decode(pv, None, 0.0).float() * 0.5 + 0.5
            wi = w.repeat_interleave(a.img_views)
            l_img = (((xh - xv).abs().mean(dim=(1, 2, 3)) + lp(xh * 2 - 1, xv * 2 - 1).flatten()) * wi).sum() / wi.sum().clamp_min(1e-6)
            # latent consistency: re-encoding the decoded views must give the same object latent.
            # why: the sampler re-encodes its own outputs, so the encoder must accept them
            v = m.encode(pred)
            l_con = ((1 - F.cosine_similarity(v.flatten(1).float(), z3.flatten(1).float().detach(), dim=1)) * (1 - w)).sum() / (1 - w).sum().clamp_min(1e-6)
            loss = l_lat + l_img + a.lat_con * l_con
            l_g = torch.zeros((), device="cuda")
            if disc is not None:  # ablation: fakes from the sampler path (pure noise at 85 deg, or one low-angle loop step)
                Bf = a.gan_batch
                e0 = sph(torch.randn(Bf, m.n_lat, m.C_lat, device="cuda"))
                gctx = torch.no_grad() if step < a.gan_start else contextlib.nullcontext()  # warm-up: discriminator only
                gctx.__enter__()
                if torch.rand(()).item() < a.gan_chain_p:
                    with torch.no_grad():
                        zz = m.encode(m.decode(e0, torch.full((Bf,), 85.0, device="cuda"))).float()
                    a2 = torch.rand(Bf, device="cuda") * 25 + 40
                    fake = m.decode(rotate_toward(zz, sph(torch.randn_like(zz)), a2), a2).float()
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
        # 5) optimiser step: learning-rate schedule, gradient average over GPUs, gradient clipping
        for pg in opt.param_groups:
            pg["lr"] = lr_at(step, a.lr, a.min_lr, a.warmup, a.steps)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if ws > 1:  # average gradients over GPUs
            for q in m.parameters():
                dist.all_reduce(q.grad, op=dist.ReduceOp.AVG)
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        l_d = torch.zeros(())
        if disc is not None:  # ablation: hinge loss + R1 for the discriminator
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
        with torch.no_grad():  # EMA of the weights
            torch._foreach_lerp_(list(ema.parameters()), list(m.parameters()), 1 - ema_decay(step, a.ema))
        if step % 100 == 0 and rank == 0:
            print(f"step {step} loss {loss.item():.4f} lat {l_lat.item():.4f} img {l_img.item():.4f} con {l_con.item():.4f} "
                  f"lr {lr_at(step, a.lr, a.min_lr, a.warmup, a.steps):.2e} g {l_g.item():.3f} d {l_d.item():.3f} "
                  f"mem {torch.cuda.max_memory_allocated() / 2 ** 30:.1f}G {time.time() - t0:.0f}s", flush=True)
    if rank == 0:
        print("R5_DONE", flush=True)
    if ws > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
