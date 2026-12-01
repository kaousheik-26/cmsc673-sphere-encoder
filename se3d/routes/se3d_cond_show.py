"""
Caption-conditioned SE3D showcase: (1) the first N of the fixed 40 test captions -> generation (CFG w) above the real test
object with that caption; (2) free-text prompts (CLIP ViT-L/14 text, as in training) -> generations, 2 seeds each;
(3) GS orbit videos (fit on the 12 generated views; ring height and 25 deg higher) for the first V test generations.
  python -m se3d.routes.se3d_cond_show --ckpt <ema> --out <dir> [--w 3 --n_test 24 --videos 6]
"""
import argparse
import json
import os
import os.path as osp
import random

import numpy as np
import torch
from PIL import Image

PROMPTS = ["a red sports car", "a wooden chair", "a teddy bear", "a white coffee mug", "a green potted plant",
           "a medieval sword", "a blue sofa", "a yellow rubber duck", "a wooden table", "a black office chair",
           "a red apple", "a small house with a red roof"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--w", type=float, default=3.0)
    p.add_argument("--n_test", type=int, default=24)
    p.add_argument("--videos", type=int, default=6)
    p.add_argument("--decoder_ckpt", default=None)
    p.add_argument("--dec_angle", type=float, default=0.0)
    p.add_argument("--split", default="/fs/nexus-scratch/vinayakg/se3d/data/r5_split_250.json")
    p.add_argument("--cond", default="/fs/nexus-projects/genwildsplat/vinayakg/se3d/cond_clipL.npz")
    p.add_argument("--captions", default="/fs/nexus-projects/genwildsplat/vinayakg/se3d/objaverse_lowring_captions.json")
    a = p.parse_args()
    from se3d.eval.gs_video import visual_hull_points, write_panels
    from se3d.geometry.cameras import orbit_w2c
    from se3d.gs.fit_gsplat import fit_gs, render_gs
    from se3d.routes.r5_sphere3d import load_se3d, load_views
    from se3d.routes.se3d_gen_select import CONFIGS, generate
    from se3d.routes.se3d_gs_consistency import CANON, K_, VIEWS, canon_cams
    from se3d.se2.wrapper import SE2

    os.makedirs(a.out, exist_ok=True)
    m, ck = load_se3d(a.ckpt); se2 = SE2("large-fdlite-256", decoder_ckpt=a.decoder_ckpt)
    dec = lambda zv: torch.cat([se2.to01(se2.decode(c, None, a.dec_angle)) for c in zv.split(12)]).clamp(0, 1)
    angles, clean = CONFIGS["A 85x4 (current)"]
    save = lambda rows, f: Image.fromarray((torch.cat([torch.cat(list(r.cpu()), 2) for r in rows], 1).permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)).save(osp.join(a.out, f), quality=90)

    # (1) test captions
    S = json.load(open(a.split)); random.seed(0); objs = sorted(random.sample(S["test"], 40))[: a.n_test]
    cz = np.load(a.cond); row = {n: i for i, n in enumerate(cz["names"])}; caps = json.load(open(a.captions))
    recs, gens = [], []
    for k, d in enumerate(objs):
        n = osp.basename(d); c = torch.from_numpy(cz["emb"][[row[n]]]).float().cuda()
        with torch.no_grad():
            x = dec(generate(m, [5000 + k], angles, clean, 12, c=c, w=a.w)[0])
        gens.append(x); save([x, load_views(d, VIEWS).cuda()], f"test_{k:02d}.jpg")
        recs.append({"set": "test", "k": k, "obj": n, "caption": caps[n], "img": f"test_{k:02d}.jpg"})
    # (2) free-text prompts
    from transformers import CLIPTextModelWithProjection, CLIPTokenizer
    tok = CLIPTokenizer.from_pretrained("openai/clip-vit-large-patch14")
    te = CLIPTextModelWithProjection.from_pretrained("openai/clip-vit-large-patch14").cuda().eval()
    with torch.no_grad():
        t = tok(PROMPTS, padding="max_length", truncation=True, max_length=77, return_tensors="pt").to("cuda")
        E = torch.nn.functional.normalize(te(**t).text_embeds.float(), dim=-1)
        for k, pr in enumerate(PROMPTS):
            xs = [dec(generate(m, [7000 + 10 * k + s], angles, clean, 12, c=E[k:k + 1], w=a.w)[0]) for s in range(2)]
            save(xs, f"prompt_{k:02d}.jpg"); recs.append({"set": "prompt", "k": k, "caption": pr, "img": f"prompt_{k:02d}.jpg"})
    # (3) GS orbit videos
    K = torch.tensor(K_, dtype=torch.float32, device="cuda"); Wc = torch.tensor(canon_cams()[0], dtype=torch.float32, device="cuda")
    for k in range(min(a.videos, len(gens))):
        xh = gens[k].permute(0, 2, 3, 1).contiguous(); xyz, col = visual_hull_points(xh, Wc, K)
        if xyz.shape[0] < 500:
            continue
        g = fit_gs(xh, Wc, K, xyz, col, iters=2000, sh_degree=0)
        azs = np.arange(0, 360, 7.5)
        with torch.no_grad():
            rend = lambda el: torch.cat([render_gs(g, torch.tensor(np.stack([orbit_w2c(z, el, CANON[1]) for z in azs[i:i + 12]]), dtype=torch.float32, device="cuda"), K, 256, 256)[0]
                                         for i in range(0, len(azs), 12)]).permute(0, 3, 1, 2).clamp(0, 1)
            write_panels(osp.join(a.out, f"test_{k:02d}_orbit.mp4"), [("generated view (nearest)", gens[k][[int(round(z / 30)) % 12 for z in azs]]),
                                                                    ("GS, ring height", rend(CANON[0])), ("GS, 25 deg higher (unseen)", rend(CANON[0] + 25))], fps=12)
        recs[k]["video"] = f"test_{k:02d}_orbit.mp4"
    json.dump({"ckpt": a.ckpt, "step": ck.get("step"), "w": a.w, "records": recs}, open(osp.join(a.out, "show.json"), "w"), indent=1)
    print("COND_SHOW_DONE", a.out)


if __name__ == "__main__":
    main()
