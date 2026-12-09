"""Experiment 1 (no training): is FrameNet-ST overfitting or underfitting on Animal Kingdom?

Weights (all built as FrameFlow mode framenet, dropout 0):
  ema4000  : EMA val-best   ak_runs/framenet_st/ckpt/top/step_00004000.pt
  ema12000 : EMA final      ak_runs/framenet_st/ckpt/final.pt
  raw12000 : RAW final      ak_runs/framenet_st/state.pt ["net"]   (non-EMA training weights)
Window sets (never test):
  val   : exactly train_ak.load_windows() val (chunk_idx 0 of each val video, has_jump 0; 151)
  train : 151 train windows (has_jump 0), one per video: random.Random(0).sample(sorted videos, 151), then
          rng.choice of that video's clean windows (sorted by chunk_idx).
Metrics:
  decoded : train_ak.evaluate (imported, unchanged): LPIPS vs real (+ per horizon), pixel motion ratio, flicker,
            FD-DINOv3, plus freeze / decoded-truth baselines (computed once per split).
  latent  : z^ = train_ak.sample_clip (framenet: exp_z0(s_k * tan(f(z0)))) on the same windows:
            err_k = mean geo(z^_k, z_k) [deg], err = mean_k err_k, motion = sum geo(z^_k, z0) / sum geo(z_k, z0),
            norm = sum ||y^|| / sum ||y||  (y = log_z0(z_k) / s_k, y^ = log_z0(z^_k) / s_k); freeze: z^_k = z0.
"""
import json
import math
import os
import os.path as osp
import random
import sys
import time

import numpy as np
import torch

VID = osp.dirname(osp.dirname(osp.dirname(osp.abspath(__file__))))  # <repo>/04_video_generation: spherevideo/, halfsphere/, scripts/
REPO = osp.dirname(VID)  # repository root: sphere/, workspace/, _setup/ (repo-relative paths resolve here)
RUN = "/fs/gamma-projects/audio/aryanvib/ak_runs/framenet_st"
OUT = osp.join(REPO, "_setup/ucf/paper/review/ak_gen_check")
sys.path.insert(0, REPO)
sys.path.insert(0, VID)
sys.path.insert(0, osp.join(VID, "scripts"))  # train_ak lives here; it imports ak_frames from here too
run_args = json.load(open(osp.join(RUN, "args.json")))
sys.argv = ["train_ak.py", "--out", OUT, "--model", "framenet"]
import train_ak  # noqa: E402  (parses the argv above at import; then we overwrite args with the run's own)

for k, v in run_args.items():
    if hasattr(train_ak.args, k) and k != "out":
        setattr(train_ak.args, k, v)
A = train_ak.args
assert A.model == "framenet" and not train_ak.FLOW
from spherevideo.frameflow import FrameFlow, log_map  # noqa: E402
from spherevideo.baselines import geo_deg  # noqa: E402

dev = torch.device("cuda")
T = A.T
WEIGHTS = {"ema4000": (osp.join(RUN, "ckpt/top/step_00004000.pt"), "net"),
           "ema12000": (osp.join(RUN, "ckpt/final.pt"), "net"),
           "raw12000": (osp.join(RUN, "state.pt"), "net")}


def load(path, key="net"):
    """As scripts/review/ak_flow_diag.load(), plus state.pt (args/s_k/net live in the same dict; mmap to CPU)."""
    ck = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    ar = ck["args"]
    ff = FrameFlow(ck["s_k"], aug_max=0.0, cond_drop=0.0, tau_mode="logit", noise_rho=ar["noise_rho"], cons_w=0.0,
                   mode=ar["model"], tau_uniform_frac=ar["tau_uniform_frac"], grad_ckpt=False, patch=ar["patch"],
                   width=ar["width"], depth=ar["depth"], heads=ar["heads"], dropout=0.0)
    assert ar["model"] == "framenet"
    ff.load_state_dict({k: v.float() for k, v in ck[key].items()})
    step = ck.get("step")
    del ck
    return ff.to(dev).eval(), step


def windows():
    train, val, info = train_ak.load_windows()
    assert len(val) == 151 and info["val_used"] == 151
    byv = {}
    for r in train:  # already has_jump == 0 (drop_jump 1) and split == train
        assert str(r["has_jump"]).strip() == "0" and r["_split"] == "train"
        byv.setdefault(r["video_id"], []).append(r)
    rng = random.Random(0)
    vids = rng.sample(sorted(byv), len(val))
    tr = [rng.choice(sorted(byv[v], key=lambda r: r["chunk_idx"])) for v in vids]
    assert not ({r["video_id"] for r in tr} & {r["video_id"] for r in val})
    return {"val": val, "train": tr}


@torch.no_grad()
def latent_metrics(ff, rows):
    dl = train_ak.loader(train_ak.AKWindows(rows, "latents", T), train_ak.ListSampler(list(range(len(rows)))), 4, 2)
    acc = {k: torch.zeros(T, dtype=torch.float64) for k in ("err", "mh", "mr", "f_err")}
    nh = ny = 0.0
    n = 0
    sk = ff.s_k[:T].view(1, T, 1, 1)
    for z, ii in dl:
        z = z.to(dev).float()
        z0, zk = z[:, 0], z[:, 1:]
        B = z0.shape[0]
        zh = train_ak.sample_clip(ff, z0, [0] * B, T)
        zz = z0[:, None].expand_as(zk).reshape(B * T, *z0.shape[1:])
        g = lambda a, b: geo_deg(a.reshape(B * T, -1), b.reshape(B * T, -1)).view(B, T).double().cpu()
        acc["err"] += g(zh, zk).sum(0)
        acc["mh"] += g(zh, zz).sum(0)
        acc["mr"] += g(zk, zz).sum(0)
        acc["f_err"] += g(zz, zk).sum(0)
        y = log_map(zz, zk.reshape(B * T, *z0.shape[1:])).view_as(zk) / sk
        yh = log_map(zz, zh.reshape(B * T, *z0.shape[1:])).view_as(zk) / sk
        nh += float(yh.flatten(1).norm(dim=1).sum())
        ny += float(y.flatten(1).norm(dim=1).sum())
        n += B
    err_k = (acc["err"] / n).tolist()
    return {"lat_err": float(np.mean(err_k)), "lat_err_k": [round(v, 4) for v in err_k],
            "lat_motion": float(acc["mh"].sum() / acc["mr"].sum()), "norm_ratio": nh / ny,
            "freeze_lat_err": float((acc["f_err"] / n).mean()), "freeze_lat_err_k": [round(v, 4) for v in (acc["f_err"] / n).tolist()],
            "n": n}


def main():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    os.makedirs(OUT, exist_ok=True)
    sets = windows()
    from halfsphere.backbone import SE2Backbone
    from halfsphere.metrics import HalfLPIPS
    bb = SE2Backbone.from_checkpoint(A.dec_job, ckpt_fname=A.dec_ckpt, dev_dir=A.dec_dev_dir, device=dev,
                                     compute_dtype=torch.bfloat16 if A.pix_bf16 else torch.float32)
    bb.g.requires_grad_(False)
    bb.g.encoder = None
    lp = HalfLPIPS(dev)
    lp.fn.requires_grad_(False)
    dino = train_ak.DinoFeats(dev)
    res = {"run": RUN, "dec": [A.dec_job, A.dec_ckpt, A.dec_dev_dir],
           "windows": {s: [(r["video_id"], r["chunk_idx"]) for r in rs] for s, rs in sets.items()},
           "base": {}, "results": {}}
    for name, (path, key) in WEIGHTS.items():
        t0 = time.time()
        ff, step = load(path, key)
        print(f"loaded {name} (step {step}) in {time.time() - t0:.0f} s", flush=True)
        for split, rows in sets.items():
            t1 = time.time()
            need = split not in res["base"]
            v = train_ak.evaluate(ff, rows, bb, lp, dino, T, 0, 1, dev, need_base=need)
            ff.eval()
            if need:
                res["base"][split] = {k: v.pop(k) for k in ("freeze_lpips", "truth_lpips", "freeze_fd_dino", "real_halves_fd_dino")}
            lm = latent_metrics(ff, rows)
            if "freeze_lat_err" not in res["base"][split]:
                res["base"][split] |= {"freeze_lat_err": lm["freeze_lat_err"], "freeze_lat_err_k": lm["freeze_lat_err_k"]}
            lm.pop("freeze_lat_err"), lm.pop("freeze_lat_err_k")
            v |= lm
            v["lpips_rel"] = v["lpips"] / res["base"][split]["freeze_lpips"]
            v["step"] = step
            res["results"][f"{name}/{split}"] = v
            print(f"{name:9s} {split:5s}: LPIPS {v['lpips']:.4f} rel {v['lpips_rel']:.4f} | lat err {v['lat_err']:.3f} "
                  f"motion {v['lat_motion']:.3f} norm {v['norm_ratio']:.3f} | pix motion {v['pix_move_ratio']:.3f} "
                  f"FD {v['fd_dino']:.2f} | base {json.dumps({k: round(x, 4) for k, x in res['base'][split].items() if not isinstance(x, list)})} "
                  f"| {time.time() - t1:.0f} s", flush=True)
        del ff
        torch.cuda.empty_cache()
        json.dump(res, open(osp.join(OUT, "results.json"), "w"), indent=1)
    write_table(res)


def write_table(res):
    K = [1, 8, 16, 32]
    L = ["# FrameNet-ST generalisation check (Animal Kingdom, 151 val vs 151 train windows)", "",
         "Decoded metrics = train_ak.evaluate (base SE2 decoder); latent metrics on the same windows. "
         "LPIPS rel = LPIPS / freeze LPIPS of that split (<1 = beats copying frame 0).", "",
         "| weights | split | LPIPS | rel. freeze | lat err (deg) | lat motion | norm ratio | pix motion | flicker | FD-DINO | "
         + " | ".join(f"LPIPS k={k}" for k in K) + " |",
         "|" + "---|" * (10 + len(K))]
    for key, v in res["results"].items():
        w, s = key.split("/")
        L.append(f"| {w} | {s} | {v['lpips']:.4f} | {v['lpips_rel']:.4f} | {v['lat_err']:.3f} | {v['lat_motion']:.3f} | "
                 f"{v['norm_ratio']:.3f} | {v['pix_move_ratio']:.3f} | {v['pix_flicker']:.4f} | {v['fd_dino']:.2f} | "
                 + " | ".join(f"{v['lpips_k'][k - 1]:.4f}" for k in K) + " |")
    for s, b in res["base"].items():
        L.append(f"| FREEZE | {s} | {b['freeze_lpips']:.4f} | 1.0000 | {b['freeze_lat_err']:.3f} | 0 | 0 | 0 | 0 | "
                 f"{b['freeze_fd_dino']:.2f} | " + " | ".join("" for _ in K) + " |")
        L.append(f"| TRUTH (decoded) | {s} | {b['truth_lpips']:.4f} | {b['truth_lpips'] / b['freeze_lpips']:.4f} | 0 | 1 | 1 | | | "
                 f"(real halves {b['real_halves_fd_dino']:.2f}) | " + " | ".join("" for _ in K) + " |")
    L += ["", "Per-horizon latent error (deg) k=1/8/16/32:", ""]
    for key, v in res["results"].items():
        L.append(f"- {key}: " + " / ".join(f"{v['lat_err_k'][k - 1]:.3f}" for k in K))
    for s, b in res["base"].items():
        L.append(f"- FREEZE/{s}: " + " / ".join(f"{b['freeze_lat_err_k'][k - 1]:.3f}" for k in K))
    open(osp.join(OUT, "table.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
