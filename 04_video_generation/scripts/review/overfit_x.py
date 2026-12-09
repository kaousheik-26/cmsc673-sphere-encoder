"""X-PREDICTION VARIANT (overfit_x.py): the network outputs the clean clip x1; velocity v = (x1 - x_t)/(1 - tau), floor 0.05.
Reviewer bug detector: can FrameFlow (mode flow | framenet) memorise N in {1, 4} HorseRiding TRAIN clips?

Standalone (does not touch scripts/train_frameflow.py). Fixed window start 0 per clip: z0 = encoder latent of frame 0,
targets z_1..z_32 from --targets cache (enc = encoder latents, so the decode round-trip is exact; search = searched).
Batch = the N clips repeated to --bs. AdamW lr 3e-4 (100-step warmup, constant), wd 0, clip 1, bf16 autocast as in
the trainer, raw weights (no EMA) for eval. Every --eval_every steps: mean train loss over the interval, sampled geodesic
error per horizon (flow: 25 Euler steps, guidance 1, temp 1, 2 samples; framenet: 1 pass).
End: decoded LPIPS (fine-tuned UCF decoder, angle 0) of predictions vs decoded targets and vs real frames, and the
decoded-target-vs-real ceiling; flow samples from 8 fresh noise seeds; fp32 (no autocast) sampling.
--pathcheck 1: no-network checks of target -> exp -> decode, a velocity oracle through FrameFlow.sample, and an oracle
through FrameFlow.forward (loss must be ~0), plus patchify/unpatchify inverse.

  python 04_video_generation/scripts/review/overfit_tiny.py --mode flow --N 1 --targets enc --out <json>
"""
import argparse
import json
import math
import os
import os.path as osp
import time

import torch
import torch.nn as nn

from halfsphere.geometry import exp_map
from spherevideo.baselines import geo_deg
from spherevideo.frameflow import FrameFlow, ClipFlowNet
from spherevideo.ucf101 import LatentStore, read_clip

p = argparse.ArgumentParser()
p.add_argument("--mode", default="flow", choices=["flow", "framenet"])
p.add_argument("--N", type=int, default=1)
p.add_argument("--targets", default="enc", choices=["enc", "search"])
p.add_argument("--enc_cache", default="workspace/ucf101_cache/fps8_imagenet256")
p.add_argument("--search_cache", default="workspace/ucf101_cache/search_smooth")
p.add_argument("--root", default="workspace/datasets/ucf101")
p.add_argument("--T", type=int, default=32)
p.add_argument("--bs", type=int, default=8)
p.add_argument("--lr", type=float, default=3e-4)
p.add_argument("--warmup", type=int, default=100)
p.add_argument("--steps", type=int, default=3000)
p.add_argument("--eval_every", type=int, default=250)
p.add_argument("--noise_rho", type=float, default=0.9)
p.add_argument("--cond_drop", type=float, default=0.1)
p.add_argument("--max_minutes", type=float, default=0)
p.add_argument("--decode", type=int, default=1)
p.add_argument("--pathcheck", type=int, default=0)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--pred", default="x", choices=["v", "x"])
p.add_argument("--src_sigma", type=float, default=1.0, help="source = frame 0 + src_sigma * noise (tangent at z0); 1 = standard noise")
p.add_argument("--viz_tag", default="", help="if set, write sample videos + sphere paths for the trajectory page")
p.add_argument("--out", required=True)
args = p.parse_args()

dev = torch.device("cuda")
torch.manual_seed(args.seed)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
T = args.T
OUT = {"args": vars(args)}


def dump():
    os.makedirs(osp.dirname(osp.abspath(args.out)), exist_ok=True)
    json.dump(OUT, open(args.out, "w"), indent=1)


def log(*a):
    print(*a, flush=True)


# ------------------------------------------------------------------ data
enc = LatentStore(args.enc_cache, ["HorseRiding"], args.root, device=dev)
tgt = enc if args.targets == "enc" else LatentStore(args.search_cache, ["HorseRiding"], args.root, device=dev)
if tgt is not enc:
    assert torch.equal(tgt.rows, enc.rows) and tgt.Z.shape == enc.Z.shape


def horizon_scale():  # = train_frameflow.horizon_scale with z0 from the encoder cache (sk_from_z0 semantics)
    acc = torch.zeros(2, T + 1, device=dev, dtype=torch.float64)
    for s, km, _ in tgt.eval_windows("train", T, 1.0):
        k = torch.arange(1, km + 1, device=dev)
        a = torch.deg2rad(geo_deg(enc.Z[s].float().expand(km, *enc.latent_shape), tgt.Z[s + k].float()))
        acc[0].index_add_(0, k, a.double())
        acc[1].index_add_(0, k, torch.ones_like(a, dtype=torch.float64))
    return (acc[0, 1:] / acc[1, 1:].clamp_min(1)).float()


s_k = horizon_scale().cpu()
rows = [r for r in enc.views("train", False).tolist() if r[1] >= T + 1]
sel = rows[:: max(1, len(rows) // 4)][:4][: args.N]  # N=1 clip is the first of the N=4 set
clips = [enc.meta[r[3]]["rel"] for r in sel]
st = torch.tensor([r[0] for r in sel], device=dev)
ar = torch.arange(1, T + 1, device=dev)
Z0 = enc.Z[st].float().clone()  # [N, 256, 384] encoder latent of frame 0
ZK = tgt.Z[(st[:, None] + ar[None]).flatten()].float().view(len(sel), T, *enc.latent_shape).clone()  # [N, T, 256, 384]
ZK_enc = enc.Z[(st[:, None] + ar[None]).flatten()].float().view(len(sel), T, *enc.latent_shape).clone()
del enc, tgt
torch.cuda.empty_cache()
N = len(sel)
real_move = geo_deg(Z0[:, None].expand_as(ZK).flatten(0, 1), ZK.flatten(0, 1)).view(N, T)
OUT.update({"clips": clips, "s_k_deg": [round(math.degrees(v), 2) for v in s_k.tolist()],
            "real_move_deg": {"mean": float(real_move.mean()), "k1": float(real_move[:, 0].mean()), "k32": float(real_move[:, -1].mean())}})
log(f"clips {clips}; s_k(deg) {[round(math.degrees(v), 1) for v in s_k[::4].tolist()]}; real move mean {real_move.mean():.2f} deg")


class XPred(nn.Module):
    """Wrap the velocity net: its output is read as the clean clip x1 (unit tangent); returns v = (x1 - x_t)/(1 - tau)."""

    def __init__(self, net):
        super().__init__()
        self.inner = net

    def forward(self, x, tau, zc, sigma, drop=None):
        x1 = self.inner(x, tau, zc, sigma, drop).float()
        return (x1 - x.float()) / (1 - tau.view(-1, 1, 1, 1).float()).clamp_min(0.05)


def build():
    m = FrameFlow(s_k, aug_max=0.0, cond_drop=args.cond_drop, tau_mode="logit", noise_rho=args.noise_rho, cons_w=0.0,
                     mode=args.mode, patch=1, width=512, depth=6, heads=8).to(dev)
    if args.pred == "x" and args.mode == "flow":
        m.net = XPred(m.net)
    if args.src_sigma != 1.0:
        _noise = m.noise
        m.noise = lambda z0, T, generator=None: _noise(z0, T, generator) * args.src_sigma  # train and sample from frame 0 + sigma*noise
    return m


def err_stats(zh):  # zh [N, T, ...] -> dict of geodesic error (deg) to the targets
    e = geo_deg(zh.flatten(0, 1), ZK.flatten(0, 1)).view(N, T)
    return {"mean": float(e.mean()), "k1": float(e[:, 0].mean()), "k32": float(e[:, -1].mean()), "max": float(e.max())}, e


# ------------------------------------------------------------------ no-network path checks
class Oracle(nn.Module):
    """Exact conditional velocity for one target per row: v = (y - x) / (1 - tau)  (straight-line flow)."""

    def __init__(self, y):
        super().__init__()
        self.y = y

    def forward(self, x, tau, zc, sigma, drop=None):
        t = tau.view(-1, 1, 1, 1).float()
        return (self.y - x.float()) / (1 - t).clamp_min(1e-6)


def pathcheck(bb, lp, real):
    ff = build().eval()
    res = {}
    with torch.no_grad():
        # 1. target -> exp, bare geometry
        y = ff.target(Z0, ZK)  # [N,T,N,D], unit scale
        zz = exp_map(Z0[:, None].expand_as(y).flatten(0, 1), (ff._tan(Z0, y) * ff.s_k.view(1, T, 1, 1)).flatten(0, 1)).view_as(ZK)
        res["roundtrip_geo_deg_max"] = float(geo_deg(zz.flatten(0, 1), ZK.flatten(0, 1)).max())
        res["y_rms_per_k"] = [round(float(v), 3) for v in y.square().mean(dim=(0, 2, 3)).sqrt()[::4]]
        # 2. same through FrameFlow.sample (framenet branch, _regress replaced by the true target)
        ffn = build().eval()
        ffn.mode = "framenet"
        ffn._regress = lambda z0, T_, sig=None, zc=None: y
        z_s = ffn.sample(Z0, T)
        res["sample_framenet_branch_oracle_geo_deg_max"] = float(geo_deg(z_s.flatten(0, 1), ZK.flatten(0, 1)).max())
        # 3. flow branch: velocity oracle integrated by FrameFlow._flow (25 Euler steps, rho 0.9 noise) from 3 noise seeds
        ffo = build().eval()
        ffo.mode = "flow"
        ffo.net = Oracle(y)
        es = []
        for sd in range(3):
            g = torch.Generator(device=dev).manual_seed(sd)
            z_f = ffo.sample(Z0, T, steps=25, guidance=1.0, temp=1.0, generator=g)
            es.append(float(geo_deg(z_f.flatten(0, 1), ZK.flatten(0, 1)).max()))
        res["sample_flow_oracle_geo_deg_max"] = max(es)
        g = torch.Generator(device=dev).manual_seed(0)
        z_h = ffo.sample(Z0, T, steps=25, method="heun", generator=g)
        res["sample_flow_oracle_heun_geo_deg_max"] = float(geo_deg(z_h.flatten(0, 1), ZK.flatten(0, 1)).max())
        # 4. loss path: FrameFlow.forward with the oracle must give ~0 (target/noise/xt/velocity convention consistent)
        ffo.train()
        ls = []
        for sd in range(4):
            g = torch.Generator(device=dev).manual_seed(100 + sd)
            ls.append(float(ffo(Z0, ZK, torch.ones(N, T, dtype=torch.bool, device=dev), generator=g).max()))
        res["flow_loss_with_oracle_max"] = max(ls)
        ffn2 = build()
        ffn2.mode = "framenet"
        ffn2._regress = lambda z0, T_, sig=None, zc=None: y
        res["framenet_loss_with_oracle_max"] = float(ffn2(Z0, ZK, torch.ones(N, T, dtype=torch.bool, device=dev)).max())
        # 5. patchify / unpatchify inverse (p = 1, 2)
        for pp in (1, 2):
            net = ClipFlowNet(patch=pp, width=64, depth=1, heads=4).to(dev)
            res[f"patchify_inverse_p{pp}_maxabs"] = float((net.unpatchify(net.patchify(ZK[:, :2])) - ZK[:, :2]).abs().max())
        # 6. decode: round-trip latents vs truth latents, pixel max-abs and LPIPS
        if bb is not None:
            d_rt, d_t = decode(bb, zz), decode(bb, ZK)
            res["decode_roundtrip_vs_truth_pix_maxabs"] = float((d_rt - d_t).abs().max())
            res["decode_roundtrip_vs_truth_lpips_mean"] = float(lp.full(d_rt.flatten(0, 1), d_t.flatten(0, 1)).mean())
            d_s = decode(bb, z_s)
            res["decode_sample_framenet_oracle_vs_truth_pix_maxabs"] = float((d_s - d_t).abs().max())
            d_f = decode(bb, z_f)
            res["decode_sample_flow_oracle_vs_truth_pix_maxabs"] = float((d_f - d_t).abs().max())
            res["decode_sample_flow_oracle_vs_truth_lpips_mean"] = float(lp.full(d_f.flatten(0, 1), d_t.flatten(0, 1)).mean())
            if real is not None:
                res["decode_roundtrip_vs_real_lpips_mean"] = float(lp.full(d_rt.flatten(0, 1), real.flatten(0, 1)).mean())
    return res


@torch.no_grad()
def decode(bb, z):  # [N, T, ...] -> [N, T, 3, H, W] in [-1, 1]
    zf = z.flatten(0, 1).float()
    x = torch.cat([bb.decode(zf[i:i + 32], 0.0) for i in range(0, zf.shape[0], 32)]).float().clamp(-1, 1)
    return x.view(*z.shape[:2], *x.shape[1:])


def load_decoder():
    from halfsphere.backbone import SE2Backbone
    from halfsphere.metrics import HalfLPIPS
    bb = SE2Backbone.from_checkpoint("sphere2-dinov3-vits16plus-pretrain-lvd1689m-base-imagenet-256px-ucf1", ckpt_fname="ep0015.pth",
                                     dev_dir="workspace/decft", device=dev, compute_dtype=torch.float32)
    lp = HalfLPIPS(dev)
    real = torch.stack([(read_clip(osp.join(args.root, "UCF-101", rel), 8.0, bb.image_size, T + 1).float() / 127.5 - 1)[1:T + 1]
                        for rel in clips]).to(dev)  # frames 1..32
    return bb, lp, real


def lp_stats(lp, a, b):  # [N,T,3,H,W] x2 -> per-horizon LPIPS summary
    L = torch.stack([lp.full(a[i], b[i]) for i in range(a.shape[0])])  # [N, T]
    return {"mean": float(L.mean()), "k1": float(L[:, 0].mean()), "k32": float(L[:, -1].mean())}


# ------------------------------------------------------------------ main
if args.pathcheck:
    bb, lp, real = load_decoder() if args.decode else (None, None, None)
    OUT["pathcheck"] = pathcheck(bb, lp, real)
    log(json.dumps(OUT["pathcheck"], indent=1))
    dump()
    raise SystemExit

ff = build()
nparam = sum(q.numel() for q in ff.parameters())
OUT["params_M"] = round(nparam / 1e6, 2)
opt = torch.optim.AdamW(ff.parameters(), lr=args.lr, betas=(0.9, 0.99), weight_decay=0.0)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / args.warmup))
bi = torch.arange(args.bs, device=dev) % N
mask = torch.ones(args.bs, T, dtype=torch.bool, device=dev)


@torch.no_grad()
def sample_eval(n_samples=2, seed=1234, autocast=True, steps=25):
    ff.eval()
    out, zs = [], []
    for j in range(1 if args.mode == "framenet" else n_samples):
        g = torch.Generator(device=dev).manual_seed(seed + j)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast):
            zh = ff.sample(Z0, T, steps=steps, guidance=1.0, temp=1.0, generator=g).float()
        zs.append(zh)
        out.append(err_stats(zh)[0])
    ff.train()
    agg = {k: sum(o[k] for o in out) / len(out) for k in ("mean", "k1", "k32")} | {"max": max(o["max"] for o in out)}
    if len(zs) > 1:
        agg["sample_spread_deg"] = float(geo_deg(zs[0].flatten(0, 1), zs[1].flatten(0, 1)).mean())
    return agg, zs


curve = []
OUT["curve"] = curve
t0 = time.time()
lsum, lcnt = 0.0, 0
ag, _ = sample_eval()
curve.append({"step": 0, "loss": None, "geo": ag})
log(f"[{args.mode} N{N} {args.targets}] {OUT['params_M']}M params; step 0 geo mean {ag['mean']:.2f} k1 {ag['k1']:.2f} k32 {ag['k32']:.2f}")
step = 0
while step < args.steps:
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss = ff(Z0[bi], ZK[bi], mask).mean()
    opt.zero_grad(set_to_none=True)
    loss.backward()
    gn = torch.nn.utils.clip_grad_norm_(ff.parameters(), 1.0)
    opt.step()
    sched.step()
    step += 1
    lsum += loss.item()
    lcnt += 1
    if step % args.eval_every == 0 or step == args.steps:
        ag, _ = sample_eval()
        rec = {"step": step, "loss": lsum / lcnt, "gnorm": float(gn), "geo": ag, "elapsed_s": round(time.time() - t0)}
        curve.append(rec)
        lsum, lcnt = 0.0, 0
        log(f"[{args.mode} N{N} {args.targets}] step {step} loss {rec['loss']:.5f} gn {rec['gnorm']:.3f} | geo mean {ag['mean']:.3f} "
            f"k1 {ag['k1']:.3f} k32 {ag['k32']:.3f} max {ag['max']:.3f}" + (f" spread {ag['sample_spread_deg']:.3f}" if "sample_spread_deg" in ag else "")
            + f" | {rec['elapsed_s']} s")
        dump()
        if args.max_minutes and time.time() - t0 > 60 * args.max_minutes:
            log("max_minutes reached")
            break
OUT["final_step"] = step

# final: fp32 sampling, many noise seeds (flow), clean loss
fin = {}
fin["bf16_2samples"], zs = sample_eval()
fin["fp32_2samples"], _ = sample_eval(autocast=False)
if args.mode == "flow":
    fin["bf16_8seeds"], zs8 = sample_eval(n_samples=8, seed=777)
    fin["bf16_8seeds_50steps"], _ = sample_eval(n_samples=2, seed=777, steps=50)
    # temp 0 (x0 = 0 noise) and temp 2 (out-of-distribution noise): memorised flow should still land on the clip
    for tp in (0.0, 2.0):
        ff.eval()
        g = torch.Generator(device=dev).manual_seed(5)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            zt = ff.sample(Z0, T, steps=25, temp=tp, generator=g).float()
        fin[f"bf16_temp{tp:g}"] = err_stats(zt)[0]
    ff.train()
OUT["final"] = fin
log("final", json.dumps(fin))
dump()

if args.decode:
    bb, lp, real = load_decoder()
    d_t = decode(bb, ZK)
    dec = {"target_vs_real_ceiling": lp_stats(lp, d_t, real)}
    if args.targets == "search":
        dec["enc_target_vs_real"] = lp_stats(lp, decode(bb, ZK_enc), real)
    for j, z in enumerate(zs[:2]):
        d_p = decode(bb, z)
        dec[f"pred{j}_vs_decoded_target"] = lp_stats(lp, d_p, d_t)
        dec[f"pred{j}_vs_real"] = lp_stats(lp, d_p, real)
        dec[f"pred{j}_vs_decoded_target_pix_maxabs"] = float((d_p - d_t).abs().max())
        dec[f"pred{j}_vs_decoded_target_pix_meanabs"] = float((d_p - d_t).abs().mean())
    OUT["decoded"] = dec
    log("decoded", json.dumps(dec))
    if args.viz_tag:
        import sys; sys.path.insert(0, osp.dirname(osp.abspath(__file__))); from overfit_viz import save_viz
        save_viz(args.viz_tag, Z0, ZK, zs[:2], bb, real, meta={"mode": args.mode, "N": N, "targets": args.targets, "steps": step, "final_geo": fin.get("bf16_2samples"), "decoded": dec})
dump()
log("done", round(time.time() - t0), "s")
