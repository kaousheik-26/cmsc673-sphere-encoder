"""
compare our two sphere-encoder methods with DPIR, DDRM and InstructIR, all at
256px on the same flowers-102 validation images.

each damage type at a mild and a heavy strength: blur std 2 and 6px (half the
512px sizes), noise std 0.2 and 0.5, patchy haze 30% and 10% (+ noise 0.02),
too bright x2 and x4 (+ noise 0.01). methods:
    loop        our anchored restoration loop, readme settings
    one-step    our one-step latent fix: the random-strength direction (64
                train images at random strengths) subtracted once, alpha 1
    undo        the known damage reversed by formula, no model (haze, too
                bright)
    dpir        DPIR (zhang et al. 2021): 8 half-quadratic-splitting steps
                with the pretrained DRUNet denoiser, lambda 0.23, and our
                exact data step (so clipping is handled too)
    ddrm        DDRM (kawar et al. 2022) via deepinv, with openai's imagenet
                256px diffusion model, 100 steps. blur, noise and haze only:
                it needs a linear damage, and clipping is not linear
    instructir  InstructIR (conde et al. 2024), told the damage in a sentence

loop, dpir and ddrm know the exact damage (strength, blur kernel, haze map).
one-step and instructir know only the damage type.

writes metrics.csv (per image), summary.json and fig_<task>.png (heavy
strength, 4 images) to <out>/.

usage:
    python baselines/compare.py
"""

import argparse
import csv
import json
import math
import os
import os.path as osp
import sys
import time
from collections import defaultdict

import numpy as np
import torch

REPO = osp.dirname(osp.dirname(osp.abspath(__file__)))
sys.path.insert(0, osp.join(REPO, "inverse"))
import run_inverse as ri  # noqa: E402
from latent_analysis import latent  # noqa: E402
from latent_shift import corrected, encode_raw, unit  # noqa: E402
from make_figure import draw_figure  # noqa: E402
from shift_direct import decode  # noqa: E402
from shift_random import degrade_each  # noqa: E402

TASKS = {
    "deblur": dict(name="Blur", levels=[2.0, 6.0], random=(1.0, 6.0), noise=0.0, mu=1000.0, passes=5,
                   prompt="Please remove the blur from this photo", fmt=lambda v: f"{v:g}px"),
    "denoise": dict(name="Noise", levels=[0.2, 0.5], random=(0.1, 0.5), noise=0.0, mu=0.0, passes=1,
                    prompt="Please remove the noise from this photo", fmt=lambda v: f"std {v:g}"),
    "dehaze": dict(name="Haze", levels=[0.3, 0.1], random=(0.1, 0.5), noise=0.02, mu=25.0, passes=3,
                   prompt="Please remove the haze from this photo", fmt=lambda v: f"{v:.0%}"),
    "overexpose": dict(name="Too bright", levels=[2.0, 4.0], random=(1.5, 4.0), noise=0.01, mu=10.0, passes=2,
                       prompt="This photo is overexposed and too bright, please fix the exposure",
                       fmt=lambda v: f"x{v:g}"),
}
METHODS = ["loop", "one-step", "undo", "dpir", "ddrm", "instructir"]
INSTRUCTIR_TASKS = ["noise", "blur", "rain", "haze", "low-light", "enhancement", "upsampling"]
ANGLE = 10.0
EXAMPLES = [0, 2, 4, 5]


"""
baselines
"""


def dpir(y, op, task, drunet, iters=8, lam=0.23):
    """DPIR: alternate an exact data step with the DRUNet denoiser, noise
    levels log-spaced from 49/255 down to the measurement noise. pure
    denoising is one denoiser pass, as in the paper"""
    if task == "denoise":
        return drunet(y, op.level).clamp(0, 1)
    sn = max(op.noise, 1 / 255)  # floor for noise-free blur
    x = op.undo(y) if op.undo(y) is not None else y
    for s in np.logspace(math.log10(49 / 255), math.log10(sn), iters):
        x = op.prox(x, y, s**2 / (lam * sn**2)).clamp(0, 1)
        x = drunet(x, float(s))
    return x.clamp(0, 1)


def ddrm_physics(dinv, op, task, size, device):
    """the damage as a decomposable linear operator shared by a batch, or None
    when it is not linear (clipping) or differs per image (haze)"""
    noise = dinv.physics.GaussianNoise(sigma=max(op.noise, 1e-3))
    if task == "deblur":
        r = max(1, math.ceil(3 * op.level))
        t = torch.arange(-r, r + 1, device=device, dtype=torch.float32)
        k = torch.exp(-0.5 * (t / op.level) ** 2)
        k = k / k.sum()
        return dinv.physics.BlurFFT(img_size=(3, size, size), filter=(k[:, None] * k[None, :])[None, None],
                                    device=device, noise_model=noise)
    if task == "denoise":
        return dinv.physics.Denoising(noise_model=noise, device=device)
    return None


def ddrm_restore(ddrm, dinv, op, task, y, size, device, seed):
    """DDRM on a batch. deepinv's DDRM shares one operator across the batch,
    so haze (a map per image) runs one image at a time, on the measurement
    with the known airlight offset removed"""
    if task == "dehaze":
        noise = dinv.physics.GaussianNoise(sigma=op.noise)
        out = []
        for i in range(len(y)):
            t = op.t[i:i + 1].expand(-1, 3, -1, -1)
            phys = dinv.physics.DecomposablePhysics(mask=t, device=device, noise_model=noise)
            out.append(ddrm(y[i:i + 1] - ri.HAZE_AIRLIGHT * (1 - t), phys, seed=seed))
        return torch.cat(out).clamp(0, 1)
    phys = ddrm_physics(dinv, op, task, size, device)
    return None if phys is None else ddrm(y, phys, seed=seed).clamp(0, 1)


class InstructIR:
    def __init__(self, repo_dir, device):
        sys.path.insert(0, repo_dir)
        from models import instructir
        from text.models import LanguageModel, LMHead
        self.model = instructir.create_model(input_channels=3, width=32, enc_blks=[2, 2, 4, 8], middle_blk_num=4,
                                             dec_blks=[2, 2, 2, 2], txtdim=256).to(device).eval()
        self.model.load_state_dict(torch.load(osp.join(repo_dir, "models/im_instructir-7d.pt"), map_location="cpu"))
        self.lm = LanguageModel(model="TaylorAI/bge-micro-v2")
        self.head = LMHead(embedding_dim=384, hidden_dim=256, num_classes=7).to(device).eval()
        self.head.load_state_dict(torch.load(osp.join(repo_dir, "models/lm_instructir-7d.pt"), map_location="cpu"))
        self.device = device

    @torch.no_grad()
    def __call__(self, y, prompt):
        embd, pred = self.head(self.lm(prompt).to(self.device))
        x = self.model(y, embd.expand(len(y), -1))
        return x.clamp(0, 1), INSTRUCTIR_TASKS[int(pred.argmax())]


"""
main
"""


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--tasks", nargs="+", default=list(TASKS), choices=list(TASKS))
    p.add_argument("--dev_dir", default=osp.join(REPO, "workspace"))
    p.add_argument("--job_dir", default="sphere2-large-flowers-256px")
    p.add_argument("--instructir_dir", default=osp.join(REPO, "workspace/baselines/InstructIR"))
    p.add_argument("--num_images", type=int, default=32)
    p.add_argument("--ddrm_steps", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=osp.join(REPO, "workspace/baselines/results"))
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)

    import deepinv as dinv
    device = "cuda"
    model, cfg, ptdtype = ri.load_model(args.dev_dir, args.job_dir, device)
    size = cfg.image_size
    data_dir = osp.join(args.dev_dir, "datasets", cfg.dataset_name)
    val, _, names = ri.load_images(data_dir, "val", args.num_images, size)
    val = val.to(device)
    train = ri.load_images(data_dir, "train", 64, size)[0].to(device)
    z_train = latent(model, train, ptdtype)
    metrics = ri.Metrics(device)
    drunet = dinv.models.DRUNet(pretrained="download").to(device).eval()
    ddrm = dinv.sampling.DDRM(denoiser=dinv.models.DiffUNet(large_model=True, pretrained="download").to(device).eval(),
                              sigmas=np.linspace(1, 0, args.ddrm_steps))
    iir = InstructIR(args.instructir_dir, device)
    nulls = lambda n: torch.full((n,), model.num_classes, device=device)  # noqa: E731
    nfe = {"loop": None, "one-step": 1, "undo": 0, "dpir": 8, "ddrm": args.ddrm_steps, "instructir": 1}

    rows, timing, routed, figs = [], defaultdict(list), {}, {}
    for task in args.tasks:
        spec = TASKS[task]
        # random-strength direction for the one-step fix
        lo, hi = spec["random"]
        lv = (lo + (hi - lo) * torch.rand(64, generator=torch.Generator().manual_seed(args.seed + 1))).tolist()
        yd = degrade_each(task, spec, train, lv, size, device, args.seed + 1)
        d = (unit(torch.cat([encode_raw(model, yd[b:b + 16], ptdtype) for b in range(0, 64, 16)])) - z_train).mean(
            0, keepdim=True)

        for level in spec["levels"]:
            op = ri.Operator(task, level, size, device, spec["noise"], "patchy")
            gen = torch.Generator().manual_seed(args.seed)
            for b in range(0, len(val), 8):
                x = val[b:b + 8]
                y = op.degrade(x, gen)
                n = len(x)
                out = {"degraded": y}

                def run(name, fn):
                    torch.cuda.synchronize()
                    t0 = time.time()
                    with torch.no_grad():
                        res = fn()
                    torch.cuda.synchronize()
                    if res is not None:
                        out[name] = res
                        timing[name].append((time.time() - t0) / n)

                torch.manual_seed(args.seed * 100003 + b)
                run("loop", lambda: ri.restore(model, y, nulls(n), [ANGLE] * spec["passes"], op, spec["mu"],
                                               "adjoint", ptdtype)[0])
                run("one-step", lambda: decode(model, corrected(encode_raw(model, y, ptdtype), d, 1.0), nulls(n),
                                               ptdtype))
                run("undo", lambda: op.undo(y))
                run("dpir", lambda: dpir(y, op, task, drunet))
                if task == "deblur" and b == 0:  # deepinv's blur must be ours
                    err = (ddrm_physics(dinv, op, task, size, device).A(x) - op.forward(x)).abs().max().item()
                    assert err < 1e-4, f"blur operators differ by {err}"
                run("ddrm", lambda: ddrm_restore(ddrm, dinv, op, task, y, size, device, args.seed))
                def instruct():
                    img, routed[task] = iir(y, spec["prompt"])  # also which task it read
                    return img
                run("instructir", instruct)

                for name, img in out.items():
                    psnr, ssim, lp = metrics(img, x)
                    for i in range(n):
                        rows.append(dict(task=task, level=level, method=name, image=names[b + i],
                                         psnr=round(float(psnr[i]), 3), ssim=round(float(ssim[i]), 4),
                                         lpips=round(float(lp[i]), 4)))
                if level == spec["levels"][-1] and b == 0:
                    figs[task] = {k: v.detach().cpu() for k, v in out.items()} | {"clean": x.cpu()}
            print(f"{task} {spec['fmt'](level)} done", flush=True)
    nfe["loop"] = {t: TASKS[t]["passes"] for t in args.tasks}

    # summary: mean per task, level and method
    agg = defaultdict(list)
    for r in rows:
        agg[(r["task"], r["level"], r["method"])].append(r)
    summary = {"nfe": nfe, "seconds_per_image": {k: float(np.mean(v)) for k, v in timing.items()},
               "instructir_routed_to": routed, "results": {}}
    for (task, level, method), rs in agg.items():
        summary["results"].setdefault(task, {}).setdefault(str(level), {})[method] = {
            k: float(np.mean([r[k] for r in rs])) for k in ("psnr", "ssim", "lpips")} | {"n": len(rs)}
    with open(osp.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    with open(osp.join(args.out, "metrics.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    for task in args.tasks:
        spec, r = TASKS[task], summary["results"][task]
        print(f"== {spec['name']} (InstructIR read the prompt as: {routed[task]})")
        for level in spec["levels"]:
            print(f"   {spec['fmt'](level):8s} " + " | ".join(
                f"{m} {r[str(level)][m]['psnr']:.2f}/{r[str(level)][m]['lpips']:.3f}"
                for m in ["degraded"] + METHODS if m in r[str(level)]))
    print("seconds per image: " + ", ".join(f"{k} {v:.3f}" for k, v in summary["seconds_per_image"].items()))

    # figures at the heaviest strength
    labels = {"degraded": "Damaged", "undo": "Undo|(no model)", "loop": "Ours: anchored loop",
              "one-step": "Ours: one-step fix", "dpir": "DPIR", "ddrm": "DDRM", "instructir": "InstructIR"}
    for task, f in figs.items():
        idx = torch.tensor(EXAMPLES)
        cols = [("Clean", f["clean"][idx], None, None)]
        for k in ["degraded", "undo", "loop", "one-step", "dpir", "ddrm", "instructir"]:
            if k in f:
                psnr, _, lp = metrics(f[k][idx].to(device), f["clean"][idx].to(device))
                cols.append((labels[k], f[k][idx], psnr, lp))
        spec = TASKS[task]
        title = f"{spec['name']} ({spec['fmt'](spec['levels'][-1])}), 256px: ours vs DPIR, DDRM and InstructIR"
        draw_figure(title, cols, [names[i] for i in EXAMPLES], 256).save(osp.join(args.out, f"fig_{task}.png"))
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
