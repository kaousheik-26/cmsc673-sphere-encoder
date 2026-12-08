"""
Pick the best generations of a caption-conditioned scoreboard row (CPU).

Rule: a sample must be realistic (DINO realism score >= tau, eval.json), CLIP must rank its own caption first among all
the row's captions (textmatch.py), and its object must cover > 2% of the image; among those, the lowest 3DGS held-out
LPIPS (most 3D consistent) wins. Writes <row>/best20.json (index, seed, object, caption, scores); render the picks with
render_picked.py.

Command line:
    python -m se3d.routes.r5_se3d.pick_best <scoreboard row dir> [--n 20]
"""
import argparse
import json
import os

import numpy as np
import torch

from se3d.routes.r5_se3d.sample import FV


def select_best(rows, n):
    """rows: dicts with realistic, top1, fg, heldout_lpips -> (passing rows, best n of them by held-out LPIPS)."""
    ok = [r for r in rows if r["realistic"] and r["top1"] and r["fg"] > 0.02]
    return ok, sorted(ok, key=lambda r: r["heldout_lpips"])[:n]


def main(argv=None):
    """Score one caption row with CLIP, apply the pick rule and write best20.json."""
    p = argparse.ArgumentParser(description="Pick the best samples of a caption scoreboard row (realistic + right caption + most consistent).")
    p.add_argument("row", help="scoreboard method folder (samples.pt + eval.json)")
    p.add_argument("--n", type=int, default=20)
    p.add_argument("--split", default="/fs/nexus-scratch/vinayakg/se3d/data/r5_split_250.json")
    p.add_argument("--cond", default="/fs/nexus-projects/genwildsplat/vinayakg/se3d/cond_clipL.npz")
    p.add_argument("--captions", default="/fs/nexus-projects/genwildsplat/vinayakg/se3d/objaverse_lowring_captions.json")
    a = p.parse_args(argv)
    torch.set_num_threads(16)
    from se3d.routes.r5_se3d.data import heldout_objects
    from se3d.routes.r5_se3d.textmatch import clip_image_embed, heldout_text, load_clip_vision, retrieval_scores
    D = a.row
    o = json.load(open(f"{D}/eval.json"))["objects"]
    names = [os.path.basename(d) for d in heldout_objects(json.load(open(a.split))["test"], len(o))]
    caps = json.load(open(a.captions))
    x = torch.load(f"{D}/samples.pt")["x"][:, FV].float() / 255
    _, _, s = retrieval_scores(clip_image_embed(load_clip_vision(), x), heldout_text(a.cond, a.split, len(o)))
    top1, own = s.argmax(1) == torch.arange(len(s)), s.diag()
    rows = [{"i": i, "seed": o[i]["seed"], "obj": names[i], "caption": caps[names[i]], "clip": float(own[i]), "top1": bool(top1[i]),
             "realistic": o[i]["realistic"], "heldout_lpips": o[i]["heldout_lpips"], "fg": o[i]["fg"]} for i in range(len(o))]
    ok, best = select_best(rows, a.n)
    print(f"{len(ok)} of {len(rows)} pass (realistic + right caption first); best {len(best)} held-out LPIPS {np.mean([r['heldout_lpips'] for r in best]):.3f} "
          f"(all {len(rows)}: {np.mean([r['heldout_lpips'] for r in rows]):.3f})")
    json.dump({"source": D, "rule": "realistic AND CLIP top-1 of all prompts AND fg>0.02, then lowest GS held-out LPIPS", "n_pass": len(ok), "best": best},
              open(f"{D}/best20.json", "w"), indent=1)
    for r in best:
        print(r["i"], round(r["heldout_lpips"], 3), round(r["clip"], 3), r["caption"][:70])


if __name__ == "__main__":
    main()
