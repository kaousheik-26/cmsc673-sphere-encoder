"""
Train R4 (LVSM decoder-only -> SE2 latent -> SE2 decoder) on DL3DV scenes.

Loss per target view: tok_weight * [SmoothL1_{0.1}(F(pred), z_tgt) + (1 - cos)] (per token,
on the sphere) + img_weight * [LPIPS-vgg + L1](D(rotate(F(pred), e, a), a), x_tgt), a ~ U[0, a_max].
z_tgt = F(E(x_tgt)) (--tok_target enc) or the latent searched to redraw x_tgt
(--tok_target search; computed once per scene and cached in --cache).
--train_decoder also fine-tunes the SE2 decoder D jointly (own learning rate --lr_dec).
Validation (fixed samples, 6 targets, decode at a = 0): targets from training frames ("train") and from
held-out frames ("heldout"); at step 0 also the baselines: LVSM's own pixel render,
SE2 re-draw D(F(E(x_tgt))), the searched latent D(z*) and copy-the-nearer-input.

Usage (single GPU, or `torchrun --standalone --nproc_per_node=4 -m ...` for DDP; see README.md for the exact runs):

    python -m se3d.routes.r4_lvsm.train --data prepped --scene_list <prep>/split10k/train.txt --frame_stride 2 \
        --n_tgt 4 --min_gap 15 --max_gap 30 --batch 3 --steps 100000 --tok_weight 0.1 --out <run dir>

Inputs: DL3DV scenes (--data local: raw subset; --data prepped: se3d/data/prep_dl3dv.py output), the released
LVSM checkpoint (model.LVSM_CKPT) and the SE2 release. Outputs in --out: config.json, model_last.pt (transformer
state dict), decoder_last.pt (bf16 SE2 decoder, --train_decoder only), history.json (validation PSNR / LPIPS),
val_*.jpg (true / ours / baselines), resume.pt (weights + optimiser for --resume).
"""
import argparse
import json
import os
import os.path as osp
import random
import time

import torch
import torch.nn.functional as F
import torch.utils.checkpoint
from torchvision.utils import save_image

from se3d.eval.metrics import _lpips_net, lpips, psnr
from se3d.routes.r2_latent_search import search
from se3d.routes.r4_lvsm.data import DL3DV_ROOT, PREP_ROOT, SceneViews, list_scenes, load_prepped, load_scene, nearer_input, prepped_scenes
from se3d.routes.r4_lvsm.model import LVSM_CKPT, LVSMSphere, load_lvsm  # LVSM_CKPT is re-exported here for older imports
from se3d.se2.wrapper import SE2


@torch.no_grad()
def frame_latents(se2, sc, kind, cache, steps=150):
    """F(E(x)) or searched z* for every frame of one scene -> fp16 [N, T, C] on CPU (cached).
    Needs the frames in RAM (small stages only; the encoder target is computed per step instead)."""
    path = osp.join(cache, f"{sc['id'].replace('/', '_')}_{kind}_n{len(sc['c2w'])}.pt")  # frame count: one cache per stride
    if osp.exists(path):
        return torch.load(path)
    out = []
    for i in range(0, len(sc["images"]), 16):
        x = sc["images"][i:i + 16].cuda().float() / 255.0
        z = se2.encode(x * 2 - 1)
        if kind == "search":
            with torch.enable_grad():
                z = search(se2, x, z, z, z, None, steps, 1e-2, 0.0, 0.0, log_every=steps)[0]["z"]
        out.append(z.half().cpu())
    out = torch.cat(out)
    os.makedirs(cache, exist_ok=True)
    torch.save(out, path)
    return out


def build_parser():
    """Command-line options of the trainer (names and defaults are part of the saved config.json)."""
    p = argparse.ArgumentParser(description="Train R4: LVSM decoder-only transformer -> SE2 latent on DL3DV.")
    p.add_argument("--scene_ids", nargs="*", default=None, help="'<bucket>/<id>'; default: first --n_scenes")
    p.add_argument("--data", choices=["local", "prepped"], default="local",
                   help="local DL3DV subset PNGs, or 256x256 scenes from se3d/data/prep_dl3dv.py (fixed order)")
    p.add_argument("--n_scenes", type=int, default=1)
    p.add_argument("--scene_list", default=None, help="file with one '<bucket>/<id>' per line (prepped data)")
    p.add_argument("--frame_stride", type=int, default=1, help="use every k-th original frame (prepped data)")
    p.add_argument("--n_tgt", type=int, default=4, help="target views per sample in training (val uses 6)")
    p.add_argument("--min_gap", type=int, default=30)
    p.add_argument("--max_gap", type=int, default=60)
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--lr_head", type=float, default=1e-3)
    p.add_argument("--img_weight", type=float, default=1.0)
    p.add_argument("--tok_weight", type=float, default=1.0)
    p.add_argument("--tok_target", choices=["enc", "search"], default="enc")
    p.add_argument("--a_max", type=float, default=0.0)
    p.add_argument("--no_init", action="store_true", help="random init instead of LVSM weights")
    p.add_argument("--init", default=None, help="start from this R4 state dict (e.g. a finished run's model_last.pt)")
    p.add_argument("--val_every", type=int, default=1000)
    p.add_argument("--cache", default="/fs/nexus-scratch/vinayakg/se3d/cache/r4_latents")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--cache_only", action="store_true", help="only compute the --tok_target search cache for these scenes")
    p.add_argument("--out", required=True)
    p.add_argument("--train_decoder", action="store_true", help="also fine-tune the SE2 decoder (jointly with the transformer)")
    p.add_argument("--lr_dec", type=float, default=1e-5)
    return p


def drop_short_scenes(scenes, max_gap):
    """-> (scenes with at least max_gap + 1 frames, ids of the dropped ones). The sampler cannot use shorter scenes."""
    short = [s["id"] for s in scenes if len(s["c2w"]) - 1 < max_gap]
    return [s for s in scenes if len(s["c2w"]) - 1 >= max_gap], short


def param_groups(net, lr, lr_head):
    """AdamW groups for the transformer: latent head at lr_head, the rest at lr; as LVSM, weight decay 0.05 only on
    >= 2-D weights (no decay on norm gains and biases). Frozen parameters (pixel_head) are left out. Order: body
    decay, body no-decay, head decay, head no-decay (the optimiser state in resume.pt depends on it)."""
    groups = []
    for head, g_lr in ((False, lr), (True, lr_head)):
        ps = [q for n, q in net.named_parameters() if q.requires_grad and n.startswith("latent_head.") == head]
        groups += [{"params": [q for q in ps if q.dim() > 1], "lr": g_lr, "weight_decay": 0.05},
                   {"params": [q for q in ps if q.dim() <= 1], "lr": g_lr, "weight_decay": 0.0}]
    return groups


def checkpoint_blocks(blocks):
    """Wrap every block's forward in activation checkpointing (recompute in backward; same outputs, less memory)."""
    for blk in blocks:
        # bind f now (default-argument trick) so each block keeps its own original forward
        blk.forward = (lambda f: (lambda *xa, **kw: torch.utils.checkpoint.checkpoint(f, *xa, use_reentrant=False, **kw)))(blk.forward)


def token_loss(z, y):
    """Latent loss between predicted and target sphere tokens [N, T, C]: SmoothL1 (beta 0.1) + (1 - mean cosine)."""
    return F.smooth_l1_loss(z, y, beta=0.1) + (1 - F.cosine_similarity(z, y, dim=-1).mean())


def image_loss(lp, xh, gt):
    """Image loss for images in [0, 1]: mean LPIPS (network lp takes [-1, 1] inputs) + mean L1."""
    return lp(xh * 2 - 1, gt * 2 - 1).mean() + (xh - gt).abs().mean()


def target_latents(scenes, b, key):
    """Cached per-frame latents scenes[s][key] for the targets (frames[:, 2:]) of batch b -> [B*Vt, T, C] (CPU, cache dtype)."""
    return torch.stack([scenes[s][key][f] for s, fr in zip(b["scene"].tolist(), b["frames"][:, 2:].tolist()) for f in fr])


def main():
    """Train the scene model end to end: load DL3DV scenes, build the model (and optionally the SE2 decoder), train, validate, save."""
    args = build_parser().parse_args()
    # multi-GPU: run under torchrun; every GPU samples its own views (own seed), gradients are averaged (DDP);
    # GPU 0 alone validates, prints and saves
    ddp = int(os.environ.get("WORLD_SIZE", "1")) > 1
    rank = int(os.environ.get("RANK", "0"))
    if ddp:
        torch.distributed.init_process_group("nccl")
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    torch.manual_seed(rank)
    random.seed(rank)
    main_proc = rank == 0
    os.makedirs(args.out, exist_ok=True)
    if main_proc:
        json.dump({"args": vars(args), "world_size": int(os.environ.get("WORLD_SIZE", "1"))}, open(osp.join(args.out, "config.json"), "w"), indent=1)
    torch.backends.cuda.matmul.allow_tf32 = True

    # ---- scenes ----
    if args.data == "local":
        ids = args.scene_ids or list_scenes()[:args.n_scenes]
        load = lambda s: load_scene(osp.join(DL3DV_ROOT, s))
    else:
        ids = args.scene_ids or (open(args.scene_list).read().split() if args.scene_list else prepped_scenes(args.n_scenes))
        # small sets stay in RAM; large sets read the JPEGs per sample
        load = lambda s: load_prepped(osp.join(PREP_ROOT, s), preload=len(ids) <= 200, stride=args.frame_stride)
    se2 = SE2("large-fdlite-256")
    scenes = []
    for s in ids:
        sc = load(s)
        sc["id"] = s
        if args.tok_target == "search":
            sc["z_search"] = frame_latents(se2, sc, "search", args.cache)
        scenes.append(sc)
    scenes, short = drop_short_scenes(scenes, args.max_gap)
    print(f"{len(scenes)} scenes, {sum(len(s['c2w']) for s in scenes)} frames (dropped {len(short)} shorter than the gap)", flush=True)
    print(f"views: 2 inputs + {args.n_tgt} targets per sample | train_decoder {args.train_decoder}", flush=True)  # keepalive start marker
    if args.cache_only:
        print("R4_CACHE_DONE", flush=True)
        return

    # ---- model, optimiser ----
    net = LVSMSphere()
    if not args.no_init:
        load_lvsm(net, LVSM_CKPT)
    if args.init:
        net.load_state_dict(torch.load(args.init, map_location="cpu", weights_only=True))
    net = net.cuda()
    model = torch.nn.parallel.DistributedDataParallel(net, device_ids=[torch.cuda.current_device()]) if ddp else net
    dec = se2.model.decoder
    if args.train_decoder:  # SE2 decoder trains too; its own DDP wrapper syncs its grads (no buffer broadcast: rank 0 validates alone)
        dec.requires_grad_(True)
        checkpoint_blocks(dec.blocks)  # activation checkpointing: the 459M decoder + its Adam state must fit next to the transformer on 24 GB
        if ddp:
            se2.model.decoder = torch.nn.parallel.DistributedDataParallel(dec, device_ids=[torch.cuda.current_device()], broadcast_buffers=False)
    groups = param_groups(net, args.lr, args.lr_head)
    if args.train_decoder:
        groups += [{"params": [q for q in dec.parameters()], "lr": args.lr_dec, "weight_decay": 0.0}]
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.95))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[g["lr"] for g in groups], total_steps=args.steps, pct_start=0.05,
                                                cycle_momentum=False)
    lp = _lpips_net("vgg", "cuda")
    # the loader always draws 6 targets; each step keeps a random n_tgt of them
    dl = iter(torch.utils.data.DataLoader(SceneViews(scenes, 6, args.min_gap, args.max_gap), batch_size=args.batch, num_workers=4))
    step_s = max(1, len(scenes) // 6)  # 6 fixed samples spread over the scenes
    vsets = {k: [SceneViews(scenes, 6, args.max_gap, args.max_gap, split=k, seed=sd)[i * step_s] for i in range(6)]
             for k, sd in (("train", 123), ("heldout", 321))}

    def zt(b, key):  # target latents [B*Vt, T, C] for frames[:, 2:]
        """Searched target latents [B*Vt, T, C] of the target frames of batch b (only with --tok_target search)."""
        return target_latents(scenes, b, key).cuda().float()

    lvsm = None  # untouched LVSM for the step-0 baseline (net may start from --init)

    @torch.no_grad()
    def validate(step, baselines=False):
        """PSNR / LPIPS of ours (and at step 0 the baselines) on the fixed validation samples; saves an image grid."""
        net.eval()
        res, grid = {}, []
        for k, items in vsets.items():
            m = {}
            for it in items:
                b = {kk: (v[None] if torch.is_tensor(v) else torch.tensor([v])) for kk, v in it.items()}
                x, r = b["x"].cuda(), b["rays"].cuda()
                gt = x[0, 2:]
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    pred = net(x[:, :2], r[:, :2], r[:, 2:])
                cand = {"ours": se2.to01(se2.decode(se2.spherify(pred[0].float())))}
                if baselines:
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        cand["lvsm_pixels"] = lvsm.render_pixels(x[:, :2], r[:, :2], r[:, 2:])[0].float().clamp(0, 1)
                    cand["se2_redraw"] = se2.to01(se2.decode(se2.encode(gt * 2 - 1)))
                    if "z_search" in scenes[0]:
                        cand["searched_latent"] = se2.to01(se2.decode(zt(b, "z_search")))
                    near = nearer_input(b["frames"][0].cuda())  # 0 = first input, 1 = second
                    cand["copy_input"] = se2.to01(se2.decode(se2.encode(x[0, :2] * 2 - 1)[near]))
                for n, xh in cand.items():
                    m.setdefault(n, {"psnr": [], "lpips": []})
                    m[n]["psnr"] += psnr(xh, gt).flatten().tolist()
                    m[n]["lpips"] += lpips(xh, gt).flatten().tolist()
                if len(grid) < 4:
                    grid.append(torch.cat([gt[:4], cand["ours"][:4]] + ([cand["lvsm_pixels"][:4], cand["se2_redraw"][:4]] if baselines else [])))
            res[k] = {n: {q: sum(v) / len(v) for q, v in d.items()} for n, d in m.items()}
        save_image(torch.cat(grid), osp.join(args.out, f"val_{step:06d}.jpg" if baselines or step % (args.val_every * 5) == 0 else "val_last.jpg"), nrow=4)
        net.train()
        return res

    # ---- resume, or step-0 baselines ----
    rpath = osp.join(args.out, "resume.pt")
    if args.resume and osp.exists(rpath):
        ck = torch.load(rpath, map_location="cpu", weights_only=False)
        net.load_state_dict(ck["net"])
        if args.train_decoder and "dec" in ck:
            dec.load_state_dict(ck["dec"])
        try:
            opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        except (ValueError, KeyError, IndexError) as ex:  # older runs saved another optimizer layout: keep weights, fresh optimizer
            print(f"optimizer state not loaded ({ex}); fresh optimizer at the same schedule point", flush=True)
            for _ in range(ck["step"]):
                sched.step()
        start, hist, base = ck["step"] + 1, ck["hist"], ck["base"]
        print(f"resumed from step {ck['step']}", flush=True)
    else:
        if main_proc:
            lvsm = load_lvsm(LVSMSphere(), LVSM_CKPT).cuda().eval()
        base = validate(0, baselines=True) if main_proc else {}
        lvsm = None
        if main_proc:
            print("BASELINES", json.dumps(base), flush=True)
        hist, start = [{"step": 0, **base}], 1
    if ddp:
        torch.distributed.barrier()

    # ---- training loop ----
    net.train()
    t0 = time.time()
    for step in range(start, args.steps + 1):
        b = next(dl)
        x, r = b["x"].cuda(non_blocking=True), b["rays"].cuda(non_blocking=True)
        sel = torch.randperm(6)[:args.n_tgt] + 2  # n_tgt of the 6 loaded targets (views 2..7)
        b["frames"] = torch.cat([b["frames"][:, :2], b["frames"][:, sel]], 1)
        gt = x[:, sel].flatten(0, 1)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            # 1) predict the SE2 latent of every selected target view from the 2 inputs (image + rays) and the target rays
            pred = model(x[:, :2], r[:, :2], r[:, sel], checkpoint=True)
        z = se2.spherify(pred.float().flatten(0, 1))
        with torch.no_grad():
            # 2) latent loss: compare with the SE2 encoder latent of the true target view
            y = se2.encode(gt * 2 - 1) if args.tok_target == "enc" else zt(b, "z_search")
        l_tok = token_loss(z, y)
        loss = args.tok_weight * l_tok
        l_img = torch.zeros(())
        # 3) image loss: decode the predicted latent with SE2 and compare pixels (LPIPS + L1).
        # why: the final output is the decoded image, so the loss must also look at pixels
        if args.img_weight > 0:
            a = torch.rand(len(z), device="cuda") * args.a_max  # decode angle (a_max 0: plain decode)
            xh = se2.decode(se2.rotate(z, se2.sample_noise(len(z)), a), None, a) * 0.5 + 0.5
            l_img = image_loss(lp, xh, gt)
            loss = loss + args.img_weight * l_img
        # 4) one optimiser step (with --train_decoder this also updates the SE2 decoder)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(net.parameters()) + (list(dec.parameters()) if args.train_decoder else []), 1.0)
        opt.step()
        sched.step()
        if step % 100 == 0 and main_proc:
            print(f"step {step} loss {loss.item():.4f} tok {l_tok.item():.4f} img {l_img.item():.4f} mem {torch.cuda.max_memory_allocated() / 1e9:.1f}G {time.time() - t0:.0f}s", flush=True)
        if (step % args.val_every == 0 or step == args.steps) and main_proc:
            v = validate(step)
            hist.append({"step": step, **v})
            print(f"VAL {step} " + " ".join(f"{k}: {d['ours']['psnr']:.2f} dB / {d['ours']['lpips']:.3f}" for k, d in v.items()), flush=True)
            torch.save(net.state_dict(), osp.join(args.out, "model_last.pt"))
            if args.train_decoder:
                torch.save({k: v.detach().to(torch.bfloat16).cpu() for k, v in dec.state_dict().items()}, osp.join(args.out, "decoder_last.pt"))
            json.dump(hist, open(osp.join(args.out, "history.json"), "w"), indent=1)
            # write then rename: a job killed mid-save never leaves a broken resume.pt
            torch.save({"net": net.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "step": step,
                        "hist": hist, "base": base, **({"dec": dec.state_dict()} if args.train_decoder else {})}, rpath + ".tmp")
            os.replace(rpath + ".tmp", rpath)
        if ddp and (step % args.val_every == 0 or step == args.steps):
            torch.distributed.barrier()
    if main_proc:
        print("R4_TRAIN_DONE", flush=True)
        print("R5_DONE (R4 train)", flush=True)  # keepalive end marker (the job watcher greps for it)
    if ddp:
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
