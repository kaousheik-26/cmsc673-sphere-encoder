"""
Fine-tune the SE2 DECODER on G-Objaverse ring views (the SE2 encoder stays frozen).

Why: SE3D predicts view latents that are slightly off the encoder's latents, and the original SE2 decoder was trained on
ImageNet-style images. Fine-tuning the decoder on object views (white background) with small latent noise gives
sharper decoded views for SE3D (scoreboard: decode at angle 20 deg with this decoder).

Each step: random objects x 2 random ring views; z = rotate(E(x), noise, a) with a = 0 (prob 0.5) or
a ~ U[0, --max_angle]; loss = LPIPS-vgg + L1 of D(z, null, a) vs x. Optional phase 2 (--se3d_ckpt): with prob --p_se3d
the decoder input is SE3D's prediction for the real object instead.
DDP via torchrun; EMA of the decoder; resumable (--ckpt). Validation on held-out TEST objects (never trained):
PSNR / LPIPS at a = 0 on 40 objects x 4 views. Saves <out>/decoder_ema_best.pt (by val LPIPS), decoder_ema_last.pt,
decoder_ema_s<step>.pt. Load with SE2("large-fdlite-256", decoder_ckpt=<file>).

Command line (the run used for the results: 4 GPUs, 20K steps, batch 4 objects per GPU):
    torchrun --standalone --nproc_per_node=4 -m se3d.train.ft_decoder_obj --out <dir> --ckpt <dir>/resume.pt
"""
import argparse
import copy
import json
import math
import os
import os.path as osp
import random
import time

import torch
import torch.distributed as dist

from se3d.routes.r5_se3d.data import LOW_RING as VIEWS
from se3d.routes.r5_se3d.data import load_views


def lr_at(step, lr, min_lr, warmup, steps):
    """Learning rate: linear warm-up from 0 to lr over `warmup` steps, then cosine decay to min_lr at `steps`."""
    if step < warmup:
        return lr * min(1.0, step / warmup)
    return min_lr + 0.5 * (lr - min_lr) * (1 + math.cos(math.pi * (step - warmup) / max(1, steps - warmup)))


class Views(torch.utils.data.Dataset):
    """One object -> 2 random ring views [2, 3, 256, 256] in [0, 1] (all 12 in order if allv)."""

    def __init__(self, dirs, seed, allv=False):
        """dirs: object folders; seed: seed of the view sampler; allv: return all ring views instead of 2."""
        self.dirs, self.rng, self.allv = dirs, random.Random(seed), allv

    def __len__(self):
        """Number of objects."""
        return len(self.dirs)

    def __getitem__(self, i):
        """Views of object i: [2, 3, 256, 256] (random pair) or [12, 3, 256, 256] (allv), in [0, 1]."""
        return load_views(self.dirs[i], VIEWS if self.allv else self.rng.sample(VIEWS, 2))


def main(argv=None):
    """Fine-tune the SE2 decoder with DDP (one process per GPU) and save EMA decoder snapshots; argv for tests."""
    p = argparse.ArgumentParser(description="Fine-tune the SE2 decoder on object ring views (see the module docstring).")
    p.add_argument("--split", default="/fs/nexus-scratch/vinayakg/se3d/data/r5_split_250.json")
    p.add_argument("--train_list", default="/fs/nexus-projects/genwildsplat/vinayakg/se3d/objaverse_lowring_list.txt")
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--batch", type=int, default=4, help="objects per GPU (x2 views)")
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--min_lr", type=float, default=2e-6)
    p.add_argument("--warmup", type=int, default=500)
    p.add_argument("--ema", type=float, default=0.999)
    p.add_argument("--max_angle", type=float, default=30.0)
    p.add_argument("--val_every", type=int, default=1000)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out", required=True)
    p.add_argument("--ckpt", required=True, help="resume file (written every --val_every steps)")
    p.add_argument("--init_decoder", default=None, help="start from a fine-tuned decoder file (e.g. phase-1 snapshot)")
    p.add_argument("--se3d_ckpt", default=None, help="phase 2: frozen SE3D; with prob --p_se3d the decoder input is SE3D's "
                   "prediction for the real object (12 views -> SE2 enc -> SE3D enc -> noise a ~ U[0, --se3d_max_angle] -> SE3D dec)")
    p.add_argument("--p_se3d", type=float, default=0.5)
    p.add_argument("--se3d_max_angle", type=float, default=60.0)
    a = p.parse_args(argv)
    # Distributed setup: one process per GPU (torchrun sets LOCAL_RANK)
    dist.init_process_group("nccl"); rank, ws = dist.get_rank(), dist.get_world_size()
    lr_ = int(os.environ.get("LOCAL_RANK", 0)); torch.cuda.set_device(lr_)
    from se3d.eval.metrics import _lpips_net, lpips, psnr
    from se3d.se2.wrapper import SE2

    # Train = split train objects + every listed object that is in neither split; val = first 40 test objects
    S = json.load(open(a.split)); seen = set(S["train"]) | set(S["test"])
    train = S["train"] + [l.strip() for l in open(a.train_list) if l.strip() and l.strip() not in seen]
    val = S["test"][:40]  # held-out test objects only
    # Model: frozen SE2 encoder, trainable decoder (optionally from an earlier fine-tune), optional frozen SE3D
    se2 = SE2("large-fdlite-256")
    dec = se2.model.decoder
    if a.init_decoder:
        dec.load_state_dict({k: v.float() for k, v in torch.load(a.init_decoder, map_location="cpu", weights_only=True).items()})
    dec.train().requires_grad_(True)
    m3 = None
    if a.se3d_ckpt:
        from se3d.routes.r5_se3d.model import load_se3d, sph
        m3, _ = load_se3d(a.se3d_ckpt); m3.requires_grad_(False)
    # EMA copy, DDP wrapper, optimizer, LPIPS loss net
    ema = copy.deepcopy(dec).eval().requires_grad_(False)
    ddp = torch.nn.parallel.DistributedDataParallel(dec, device_ids=[lr_], find_unused_parameters=True)
    opt = torch.optim.AdamW(dec.parameters(), lr=a.lr, weight_decay=0.0, betas=(0.9, 0.99))
    lp = _lpips_net("vgg", "cuda")
    # Resume decoder, EMA, optimizer, step, best val LPIPS and history if the resume file exists
    start, best, hist = 0, 9.0, []
    if osp.exists(a.ckpt):
        ck = torch.load(a.ckpt, map_location="cuda", weights_only=False)
        dec.load_state_dict(ck["dec"]); ema.load_state_dict(ck["ema"]); opt.load_state_dict(ck["opt"])
        start, best, hist = ck["step"], ck["best"], ck["hist"]
        if rank == 0:
            print(f"RESUMED from {a.ckpt} at step {start}", flush=True)
    os.makedirs(a.out, exist_ok=True)
    if rank == 0:
        print(f"views {VIEWS} train objects {len(train)} (x12 views) val {len(val)} test objects | world {ws} batch/GPU {a.batch}x2 "
              f"| decoder params {sum(q.numel() for q in dec.parameters()) / 1e6:.1f}M", flush=True)
    # Data: the SE3D branch needs all 12 views per object; why: seeds include rank and start step so a resumed
    # run does not repeat the same view pairs
    allv = m3 is not None
    sampler = torch.utils.data.DistributedSampler(Views(train, 1000 * rank + start, allv), num_replicas=ws, rank=rank, seed=start)
    dl = iter(torch.utils.data.DataLoader(Views(train, 1000 * rank + start, allv), batch_size=a.batch, sampler=sampler,
                                          num_workers=a.workers, pin_memory=True, drop_last=True, persistent_workers=True))
    null = torch.full((2 * a.batch,), se2.null_class, device="cuda", dtype=torch.long)
    vx = torch.stack([load_views(d, [VIEWS[i] for i in (0, 3, 6, 9)]) for d in val]).flatten(0, 1)  # [160,3,256,256]

    @torch.no_grad()
    def validate(net):
        """PSNR / LPIPS of decoder `net` on the val views, decoded at angle 0 with the null class -> dict of floats."""
        ps, ls = [], []
        for i in range(0, len(vx), 16):
            x = vx[i:i + 16].cuda()
            z = se2.encode(x * 2 - 1)
            with se2.autocast():
                xh = (net(z, torch.full((len(x),), se2.null_class, device="cuda", dtype=torch.long),
                          alpha=torch.zeros(len(x), 1, 1, device="cuda")).float() * 0.5 + 0.5).clamp(0, 1)
            ps.append(psnr(xh, x)); ls.append(lpips(xh, x))
        return {"psnr": torch.cat(ps).mean().item(), "lpips": torch.cat(ls).mean().item()}

    if rank == 0 and start == 0:
        hist.append({"step": 0, **validate(ema)}); print("val@0 (released decoder)", hist[-1], flush=True)
    t0 = time.time()
    for step in range(start + 1, a.steps + 1):
        # Set the LR; get the next batch (a new loader with a new seed when the old one ends)
        lr = lr_at(step, a.lr, a.min_lr, a.warmup, a.steps)
        for g in opt.param_groups:
            g["lr"] = lr
        try:
            x = next(dl)
        except StopIteration:
            dl = iter(torch.utils.data.DataLoader(Views(train, step, allv), batch_size=a.batch, sampler=sampler, num_workers=a.workers, pin_memory=True, drop_last=True))
            x = next(dl)
        x = x.cuda(non_blocking=True)
        if m3 is not None:  # [B,12,...] -> per object 2 random views; SE3D branch for a share of the objects
            Bo = x.shape[0]
            with torch.no_grad():
                zall = se2.encode(x.flatten(0, 1) * 2 - 1).view(Bo, len(VIEWS), 256, -1)
                use3 = torch.rand(Bo, device="cuda") < a.p_se3d
                if use3.any():
                    a3 = a.se3d_max_angle * torch.rand(int(use3.sum()), device="cuda")
                    t3 = torch.deg2rad(a3).view(-1, 1, 1)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        l3 = m3.encode(zall[use3]).float()
                        zp = m3.decode(sph(torch.cos(t3) * l3 + torch.sin(t3) * sph(torch.randn_like(l3))), a3).float()
                    zall[use3] = zp
            # Keep 2 random views per object (images and their latents); SE3D latents get no extra noise (angle 0)
            pick = torch.stack([torch.randperm(len(VIEWS), device="cuda")[:2] for _ in range(Bo)])
            x = torch.gather(x, 1, pick.view(Bo, 2, 1, 1, 1).expand(-1, -1, *x.shape[2:])).flatten(0, 1)
            z0 = torch.gather(zall, 1, pick.view(Bo, 2, 1, 1).expand(-1, -1, *zall.shape[2:])).flatten(0, 1)
            B = x.shape[0]
            from3 = use3.repeat_interleave(2)
            ang = torch.where(from3 | (torch.rand(B, device="cuda") < 0.5), torch.zeros(B, device="cuda"), a.max_angle * torch.rand(B, device="cuda"))
            with torch.no_grad():
                z = torch.where(from3.view(B, 1, 1), z0, se2.rotate(z0, se2.sample_noise(B), ang))
        else:
            x = x.flatten(0, 1)  # [2B,3,256,256]
            B = x.shape[0]
            # Half the views at angle 0 (plain reconstruction), half at a ~ U[0, max_angle] (noisy latent)
            ang = torch.where(torch.rand(B, device="cuda") < 0.5, torch.zeros(B, device="cuda"), a.max_angle * torch.rand(B, device="cuda"))
            with torch.no_grad():
                z = se2.rotate(se2.encode(x * 2 - 1), se2.sample_noise(B), ang)
        # Decode with the null class and the angle condition; loss = LPIPS-vgg + L1; clip grads at 1; EMA update
        with se2.autocast():
            xh = ddp(z, null[:B], alpha=torch.deg2rad(ang).view(B, 1, 1)).float() * 0.5 + 0.5
        loss = lp(xh * 2 - 1, x * 2 - 1).mean() + (xh - x).abs().mean()
        opt.zero_grad(set_to_none=True); loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(dec.parameters(), 1.0); opt.step()
        with torch.no_grad():
            for pe, pm in zip(ema.parameters(), dec.parameters()):
                pe.lerp_(pm, 1 - a.ema)
        if rank == 0 and step % 100 == 0:
            print(f"step {step} loss {loss.item():.4f} gn {gn.item():.3f} lr {lr:.2e} mem {torch.cuda.max_memory_allocated() / 1e9:.1f}G {time.time() - t0:.0f}s", flush=True)
        # Every val_every steps (rank 0): validate the EMA, save bf16 snapshots (last / every 5K / best by LPIPS)
        # and the resume file (written to .tmp, then renamed, so a crash never leaves a broken file)
        if step % a.val_every == 0 or step == a.steps:
            if rank == 0:
                hist.append({"step": step, **validate(ema)}); print(f"val@{step}", hist[-1], flush=True)
                sd = {k: v.detach().to(torch.bfloat16).cpu() for k, v in ema.state_dict().items()}
                torch.save(sd, osp.join(a.out, "decoder_ema_last.pt"))
                if step % 5000 == 0:
                    torch.save(sd, osp.join(a.out, f"decoder_ema_s{step}.pt"))
                if hist[-1]["lpips"] < best:
                    best = hist[-1]["lpips"]; torch.save(sd, osp.join(a.out, "decoder_ema_best.pt"))
                json.dump(hist, open(osp.join(a.out, "val_history.json"), "w"), indent=1)
                torch.save({"dec": dec.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(), "step": step, "best": best, "hist": hist}, a.ckpt + ".tmp")
                os.replace(a.ckpt + ".tmp", a.ckpt)
            dist.barrier()
    if rank == 0:
        print(f"R5_DONE decoder fine-tune; best val LPIPS {best:.4f}", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
