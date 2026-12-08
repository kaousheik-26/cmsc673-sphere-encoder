"""
Evaluate R4 models on DL3DV scenes that no model trained on (held-out test scenes).

Scenes: --scene_list (e.g. split10k/test.txt), else the fixed scene order, scenes --first .. --first+--n
(every early run trains on the first n_scenes <= 1000 of the same order).
Per scene --samples fixed samples: 2 inputs --gap frames apart, 6 targets between; decode at a = 0.
Rows: each model in --models (<dir>/model_last.pt, plus <dir>/decoder_last.pt when the run fine-tuned the
SE2 decoder), the released LVSM (its own pixels), SE2 re-draw of the true view (reference only: it uses the
true image) and copy-the-nearer-input.

Usage (one GPU):

    python -m se3d.routes.r4_lvsm.eval_unseen --models <run dir> [<run dir> ...] \
        --scene_list <prep>/split10k/test.txt --frame_stride 2 --gap 60 --samples 2 --out <file prefix>

Output: <out>.json = {"scenes", "samples_per_scene", "gap", "results": {row: {"psnr", "lpips", "per_scene"}}}
and a printed table (mean PSNR / LPIPS over all target views).
"""
import argparse
import copy
import json
import os.path as osp

import torch

from se3d.eval.metrics import lpips, psnr
from se3d.routes.r4_lvsm.data import PREP_ROOT, SceneViews, load_prepped, nearer_input
from se3d.routes.r4_lvsm.model import LVSM_CKPT, LVSMSphere, load_lvsm
from se3d.se2.wrapper import SE2


def build_parser():
    """Command-line options of the held-out evaluation."""
    p = argparse.ArgumentParser(description="Evaluate R4 models, LVSM and SE2 references on held-out DL3DV scenes.")
    p.add_argument("--models", nargs="+", required=True, help="run dirs (model_last.pt)")
    p.add_argument("--scene_list", default=None, help="file of test scenes (e.g. split10k/test.txt); overrides --first/--n")
    p.add_argument("--frame_stride", type=int, default=1, help="use every k-th frame (match the models' training)")
    p.add_argument("--first", type=int, default=1000)
    p.add_argument("--n", type=int, default=50)
    p.add_argument("--samples", type=int, default=2)
    p.add_argument("--gap", type=int, default=60)
    p.add_argument("--out", required=True)
    return p


def sample_order(n_scenes, samples):
    """Dataset indices of the evaluation samples: scene by scene, `samples` per scene.
    Index k * n_scenes + i is sample k of scene i (SceneViews with a seed maps index j to scene j % n_scenes)."""
    return [k * n_scenes + i for i in range(n_scenes) for k in range(samples)]


def summarise(per_row):
    """{row: {scene: {"psnr": [..], "lpips": [..]}}} -> {row: {"psnr", "lpips" (means over all views), "per_scene": {scene: means}}}."""
    res = {}
    for name, per in per_row.items():
        allp = [v for s in per.values() for v in s["psnr"]]
        alll = [v for s in per.values() for v in s["lpips"]]
        res[name] = {"psnr": sum(allp) / len(allp), "lpips": sum(alll) / len(alll),
                     "per_scene": {s: {"psnr": sum(v["psnr"]) / len(v["psnr"]), "lpips": sum(v["lpips"]) / len(v["lpips"])} for s, v in per.items()}}
    return res


@torch.no_grad()
def main():
    """Evaluate on held-out scenes: baselines (LVSM, SE2 re-draw, copy input) and each of our runs on the same fixed samples."""
    args = build_parser().parse_args()
    order = (open(args.scene_list).read().split() if args.scene_list
             else open(osp.join(PREP_ROOT, "scenes.txt")).read().split()[args.first:args.first + args.n])
    ids = [s for s in order if osp.exists(osp.join(PREP_ROOT, s, "cams.json"))]
    gap = args.gap // args.frame_stride  # --gap is in original frames
    scenes = [load_prepped(osp.join(PREP_ROOT, s), stride=args.frame_stride) for s in ids]
    keep = [i for i, sc in enumerate(scenes) if len(sc["c2w"]) - 1 >= gap]  # scenes too short for the gap are skipped
    ids, scenes = [ids[i] for i in keep], [scenes[i] for i in keep]
    ds = SceneViews(scenes, 6, gap, gap, seed=7)  # seed: the same samples for every model
    # the same fixed samples (2 inputs + 6 targets) for every method, so all rows are comparable
    items = [ds[j] for j in sample_order(len(scenes), args.samples)]
    print(f"{len(scenes)} unseen scenes, {len(items)} samples", flush=True)
    se2 = SE2("large-fdlite-256")
    lp_ps = {}  # row -> scene -> {"psnr": [...], "lpips": [...]}

    def score(name, xh, gt, sc):
        """Add the per-view PSNR / LPIPS of prediction xh vs truth gt to row `name`, scene `sc`."""
        d = lp_ps.setdefault(name, {})
        d.setdefault(sc, {"psnr": [], "lpips": []})
        d[sc]["psnr"] += psnr(xh, gt).flatten().tolist()
        d[sc]["lpips"] += lpips(xh, gt).flatten().tolist()

    # ---- baselines and reference (released SE2 decoder) ----
    lvsm = load_lvsm(LVSMSphere(), LVSM_CKPT).cuda().eval()
    for it in items:
        x, r, sc = it["x"][None].cuda(), it["rays"][None].cuda(), ids[it["scene"]]
        gt = x[0, 2:]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            score("LVSM released (pixels)", lvsm.render_pixels(x[:, :2], r[:, :2], r[:, 2:])[0].float().clamp(0, 1), gt, sc)
        score("SE2 re-draw of the true view (reference)", se2.to01(se2.decode(se2.encode(gt * 2 - 1))), gt, sc)
        near = nearer_input(it["frames"].cuda())
        score("copy the nearer input", se2.to01(se2.decode(se2.encode(x[0, :2] * 2 - 1)[near])), gt, sc)
    del lvsm

    # ---- our models (each with its own fine-tuned SE2 decoder if it has one) ----
    released_dec = copy.deepcopy(se2.model.decoder.state_dict())
    for d in args.models:
        dp = osp.join(d, "decoder_last.pt")  # jointly fine-tuned SE2 decoder of this run (train.py --train_decoder)
        se2.model.decoder.load_state_dict({k: v.float() for k, v in torch.load(dp, map_location="cpu", weights_only=True).items()} if osp.exists(dp) else released_dec)
        print(f"{d}: decoder = {dp if osp.exists(dp) else 'released'}", flush=True)
        net = LVSMSphere()
        net.load_state_dict(torch.load(osp.join(d, "model_last.pt"), map_location="cpu", weights_only=True))
        net = net.cuda().eval()
        name = "ours: " + osp.basename(d.rstrip("/"))
        for it in items:
            x, r = it["x"][None].cuda(), it["rays"][None].cuda()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                z = net(x[:, :2], r[:, :2], r[:, 2:])[0].float()
            score(name, se2.to01(se2.decode(se2.spherify(z))), x[0, 2:], ids[it["scene"]])
        del net

    # mean over scenes, write the json and print one line per method
    res = summarise(lp_ps)
    for name in res:
        print(f"{name:45s} {res[name]['psnr']:6.2f} dB  LPIPS {res[name]['lpips']:.3f}", flush=True)
    json.dump({"scenes": ids, "samples_per_scene": args.samples, "gap": args.gap, "results": res}, open(args.out + ".json", "w"), indent=1)
    print("R4_EVAL_UNSEEN_DONE", flush=True)


if __name__ == "__main__":
    main()
