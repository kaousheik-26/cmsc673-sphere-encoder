"""
compare our two sphere-encoder methods with all-in-one restoration models
(PromptIR, DA-CLIP, InstructIR), all at 256px on the same flowers-102
validation images.

each damage type at a mild and a heavy strength: blur std 2 and 6px (half the
512px sizes), noise std 0.2 and 0.5, patchy haze 30% and 10% (+ noise 0.02),
too bright x2 and x4 (+ noise 0.01). methods:
    loop        our anchored restoration loop, readme settings
    one-step    our one-step latent fix: the random-strength direction (64
                train images at random strengths) subtracted once, alpha 1
    undo        the known damage reversed by formula, no model (haze, too
                bright)
    promptir    PromptIR (potlapalli et al. 2023), the official all-in-one
                checkpoint (trained on noise, rain and haze). blind
    daclip      DA-CLIP (luo et al. 2024): the universal IR-SDE restoration
                model conditioned on DA-CLIP, 100 steps (trained on 10
                damage types incl. motion blur, haze, noise, low light). blind
    instructir  InstructIR (conde et al. 2024), told the damage in a sentence

loop knows the exact damage (strength, blur kernel, haze map). one-step and
instructir know only the damage type. promptir and daclip know nothing.

writes metrics.csv (per image), summary.json and fig_<task>.png (heavy
strength, 4 images) to <out>/.

usage:
    python baselines/compare.py
"""

import argparse
import csv
import json
import os
import os.path as osp
import sys
import time
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F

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
METHODS = ["loop", "one-step", "undo", "promptir", "daclip", "instructir"]
INSTRUCTIR_TASKS = ["noise", "blur", "rain", "haze", "low-light", "enhancement", "upsampling"]
ANGLE = 10.0
EXAMPLES = [0, 2, 4, 5]


"""
baselines. each repo ships top-level packages with common names (models,
utils, net, ...), so each is imported with its own path, and those packages
are dropped from sys.modules afterwards for the next repo
"""


def isolated(paths, names, build):
    saved = list(sys.path)
    sys.path[:0] = paths
    try:
        return build()
    finally:
        sys.path[:] = saved
        for m in [m for m in sys.modules if m.split(".")[0] in names]:
            del sys.modules[m]


class PromptIR:
    def __init__(self, repo_dir, device):
        def build():
            from net.model import PromptIR as Net
            ck = torch.load(osp.join(repo_dir, "ckpt/model.ckpt"), map_location="cpu", weights_only=False)
            net = Net(decoder=True)
            net.load_state_dict({k[4:]: v for k, v in ck["state_dict"].items() if k.startswith("net.")})
            return net.to(device).eval()
        self.net = isolated([repo_dir], {"net", "utils"}, build)

    @torch.no_grad()
    def __call__(self, y):
        return self.net(y).clamp(0, 1)


class DACLIP:
    CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
    CLIP_STD = (0.26862954, 0.26130258, 0.27577711)

    def __init__(self, repo_dir, device):
        uir = osp.join(repo_dir, "universal-image-restoration")

        def build():
            import open_clip
            import options as option
            import utils as util
            from models import create_model
            opt = option.dict_to_nonedict(option.parse(
                osp.join(uir, "config/daclip-sde/options/test.yml"), is_train=False))
            opt["path"]["pretrain_model_G"] = osp.join(repo_dir, "pretrained/universal-ir.pth")
            opt["path"]["daclip"] = osp.join(repo_dir, "pretrained/daclip_ViT-B-32.pt")
            # the checkpoints store numpy scalars under numpy 1 names
            safe = [(np._core.multiarray.scalar, "numpy.core.multiarray.scalar"), np.dtype,
                    type(np.dtype("float64")), type(np.dtype("float32")), type(np.dtype("int64"))]
            with torch.serialization.safe_globals(safe):
                model = create_model(opt)
                clip, _ = open_clip.create_model_from_pretrained("daclip_ViT-B-32", pretrained=opt["path"]["daclip"])
            sde = util.IRSDE(max_sigma=opt["sde"]["max_sigma"], T=opt["sde"]["T"], schedule=opt["sde"]["schedule"],
                             eps=opt["sde"]["eps"], device=model.device)
            sde.set_model(model.model)
            return model, clip.to(device).eval(), sde
        self.model, self.clip, self.sde = isolated(
            [osp.join(uir, "config/daclip-sde"), uir], {"open_clip", "options", "utils", "models", "data"}, build)
        self.mean = torch.tensor(self.CLIP_MEAN, device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(self.CLIP_STD, device=device).view(1, 3, 1, 1)
        self.device = device

    @torch.no_grad()
    def __call__(self, y):
        # what predict.py does: clip context from a 224px view, then the sde
        c = F.interpolate(y, size=224, mode="bicubic", align_corners=False)
        with torch.autocast("cuda"):
            img_ctx, deg_ctx = self.clip.encode_image((c - self.mean) / self.std, control=True)
        lq = y.cpu()
        self.model.feed_data(self.sde.noise_state(lq), lq, text_context=deg_ctx.float(),
                             image_context=img_ctx.float())
        self.model.test(self.sde)
        return self.model.output.to(self.device).clamp(0, 1)


class InstructIR:
    def __init__(self, repo_dir, device):
        def build():
            from models import instructir
            from text.models import LanguageModel, LMHead
            model = instructir.create_model(input_channels=3, width=32, enc_blks=[2, 2, 4, 8], middle_blk_num=4,
                                            dec_blks=[2, 2, 2, 2], txtdim=256).to(device).eval()
            model.load_state_dict(torch.load(osp.join(repo_dir, "models/im_instructir-7d.pt"), map_location="cpu"))
            head = LMHead(embedding_dim=384, hidden_dim=256, num_classes=7).to(device).eval()
            head.load_state_dict(torch.load(osp.join(repo_dir, "models/lm_instructir-7d.pt"), map_location="cpu"))
            return model, LanguageModel(model="TaylorAI/bge-micro-v2"), head
        self.model, self.lm, self.head = isolated([repo_dir], {"models", "text", "utils"}, build)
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
    p.add_argument("--baselines_dir", default=osp.join(REPO, "workspace/baselines"))
    p.add_argument("--num_images", type=int, default=32)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=osp.join(REPO, "workspace/baselines/results"))
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)

    device = "cuda"
    model, cfg, ptdtype = ri.load_model(args.dev_dir, args.job_dir, device)
    size = cfg.image_size
    data_dir = osp.join(args.dev_dir, "datasets", cfg.dataset_name)
    val, _, names = ri.load_images(data_dir, "val", args.num_images, size)
    val = val.to(device)
    train = ri.load_images(data_dir, "train", 64, size)[0].to(device)
    z_train = latent(model, train, ptdtype)
    metrics = ri.Metrics(device)
    promptir = PromptIR(osp.join(args.baselines_dir, "PromptIR"), device)
    daclip = DACLIP(osp.join(args.baselines_dir, "daclip-uir"), device)
    iir = InstructIR(osp.join(args.baselines_dir, "InstructIR"), device)
    nulls = lambda n: torch.full((n,), model.num_classes, device=device)  # noqa: E731
    nfe = {"loop": None, "one-step": 1, "undo": 0, "promptir": 1, "daclip": daclip.sde.T, "instructir": 1}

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

                def instruct():
                    img, routed[task] = iir(y, spec["prompt"])  # also which task it read
                    return img

                torch.manual_seed(args.seed * 100003 + b)
                run("loop", lambda: ri.restore(model, y, nulls(n), [ANGLE] * spec["passes"], op, spec["mu"],
                                               "adjoint", ptdtype)[0])
                run("one-step", lambda: decode(model, corrected(encode_raw(model, y, ptdtype), d, 1.0), nulls(n),
                                               ptdtype))
                run("undo", lambda: op.undo(y))
                run("promptir", lambda: promptir(y))
                torch.manual_seed(args.seed * 100003 + b)
                run("daclip", lambda: daclip(y))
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
              "one-step": "Ours: one-step fix", "promptir": "PromptIR", "daclip": "DA-CLIP", "instructir": "InstructIR"}
    for task, f in figs.items():
        idx = torch.tensor(EXAMPLES)
        cols = [("Clean", f["clean"][idx], None, None)]
        for k in ["degraded", "undo", "loop", "one-step", "promptir", "daclip", "instructir"]:
            if k in f:
                psnr, _, lp = metrics(f[k][idx].to(device), f["clean"][idx].to(device))
                cols.append((labels[k], f[k][idx], psnr, lp))
        spec = TASKS[task]
        title = f"{spec['name']} ({spec['fmt'](spec['levels'][-1])}), 256px: ours vs PromptIR, DA-CLIP and InstructIR"
        draw_figure(title, cols, [names[i] for i in EXAMPLES], 256).save(osp.join(args.out, f"fig_{task}.png"))
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
