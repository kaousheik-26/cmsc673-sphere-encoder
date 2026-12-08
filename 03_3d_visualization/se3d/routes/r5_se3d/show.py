"""
Text-to-3D showcase of a caption-conditioned SE3D checkpoint.

  (1) held-out captions : the first --n_test of the 40 fixed held-out test objects (data.heldout_objects); for each,
                          the generation from its caption (CFG weight --w) above the real object with that caption
  (2) free-text prompts : PROMPTS -> CLIP ViT-L/14 text embedding (as in training) -> 2 generations per prompt
  (3) orbit videos      : 3DGS fit on the 12 generated views of the first --videos held-out captions

Command line (best setting: guidance 3, fine-tuned SE2 decoder at decode angle 20 deg):
    python -m se3d.routes.r5_se3d.show --ckpt se3d_clean_inj_ema_s60000.pt --decoder_ckpt decoder_final_best.pt \
        --dec_angle 20 --w 3 --out <dir>
Outputs in --out: test_XX.jpg (generation row above the real row), prompt_XX.jpg (2 seeds), test_XX_orbit.mp4, show.json.
"""
import argparse
import json
import os
import os.path as osp

import torch

PROMPTS = ["a red sports car", "a wooden chair", "a teddy bear", "a white coffee mug", "a green potted plant",
           "a medieval sword", "a blue sofa", "a yellow rubber duck", "a wooden table", "a black office chair",
           "a red apple", "a small house with a red roof"]


def clip_text_embed(prompts, device="cuda"):
    """Free-text prompts -> unit CLIP ViT-L/14 text embeddings [len(prompts), 768] (the caption space of training)."""
    from transformers import CLIPTextModelWithProjection, CLIPTokenizer
    tok = CLIPTokenizer.from_pretrained("openai/clip-vit-large-patch14")
    te = CLIPTextModelWithProjection.from_pretrained("openai/clip-vit-large-patch14").to(device).eval()
    with torch.no_grad():
        t = tok(prompts, padding="max_length", truncation=True, max_length=77, return_tensors="pt").to(device)
        return torch.nn.functional.normalize(te(**t).text_embeds.float(), dim=-1)


def main(argv=None):
    """Generate the showcase: held-out captions next to the real objects, free-text prompts, and 3DGS orbit videos."""
    p = argparse.ArgumentParser(description="Text-to-3D showcase of a caption-conditioned SE3D checkpoint (see the module docstring).")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--w", type=float, default=3.0, help="classifier-free guidance weight")
    p.add_argument("--n_test", type=int, default=24)
    p.add_argument("--videos", type=int, default=6)
    p.add_argument("--decoder_ckpt", default=None, help="fine-tuned SE2 decoder (se3d/train/ft_decoder_obj.py)")
    p.add_argument("--dec_angle", type=float, default=0.0)
    p.add_argument("--split", default="/fs/nexus-scratch/vinayakg/se3d/data/r5_split_250.json")
    p.add_argument("--cond", default="/fs/nexus-projects/genwildsplat/vinayakg/se3d/cond_clipL.npz")
    p.add_argument("--captions", default="/fs/nexus-projects/genwildsplat/vinayakg/se3d/objaverse_lowring_captions.json")
    a = p.parse_args(argv)
    from se3d.routes.r5_se3d.data import caption_embeddings, heldout_objects, load_views
    from se3d.routes.r5_se3d.gs_consistency import CANON, K_, VIEWS, canon_cams, fit_views, orbit_video, save_rows
    from se3d.routes.r5_se3d.model import load_se3d
    from se3d.routes.r5_se3d.sample import config, generate
    from se3d.se2.wrapper import SE2

    os.makedirs(a.out, exist_ok=True)
    m, ck = load_se3d(a.ckpt); se2 = SE2("large-fdlite-256", decoder_ckpt=a.decoder_ckpt)
    dec = lambda zv: torch.cat([se2.to01(se2.decode(c, None, a.dec_angle)) for c in zv.split(12)]).clamp(0, 1)
    angles, clean = config("A")
    save = lambda rows, f: save_rows(osp.join(a.out, f), rows, quality=90)

    # (1) held-out captions
    objs = heldout_objects(json.load(open(a.split))["test"], 40)[: a.n_test]
    caps = json.load(open(a.captions))
    C = caption_embeddings(a.cond, [osp.basename(d) for d in objs]).cuda()
    recs, gens = [], []
    for k, d in enumerate(objs):
        n = osp.basename(d)
        with torch.no_grad():
            x = dec(generate(m, [5000 + k], angles, clean, 12, c=C[k:k + 1], w=a.w)[0])
        gens.append(x); save([x, load_views(d, VIEWS).cuda()], f"test_{k:02d}.jpg")
        recs.append({"set": "test", "k": k, "obj": n, "caption": caps[n], "img": f"test_{k:02d}.jpg"})
    # (2) free-text prompts
    E = clip_text_embed(PROMPTS)
    with torch.no_grad():
        for k, pr in enumerate(PROMPTS):
            xs = [dec(generate(m, [7000 + 10 * k + s], angles, clean, 12, c=E[k:k + 1], w=a.w)[0]) for s in range(2)]
            save(xs, f"prompt_{k:02d}.jpg"); recs.append({"set": "prompt", "k": k, "caption": pr, "img": f"prompt_{k:02d}.jpg"})
    # (3) 3DGS orbit videos
    K = torch.tensor(K_, dtype=torch.float32, device="cuda"); Wc = torch.tensor(canon_cams()[0], dtype=torch.float32, device="cuda")
    for k in range(min(a.videos, len(gens))):
        g, _ = fit_views(gens[k], Wc, K, list(range(12)), 2000, ball_if_empty=False)
        if g is None:
            continue
        with torch.no_grad():
            orbit_video(osp.join(a.out, f"test_{k:02d}_orbit.mp4"), gens[k], g, K, CANON[0], CANON[1],
                        labels=("generated view (nearest)", "GS, ring height", "GS, 25 deg higher (unseen)"))
        recs[k]["video"] = f"test_{k:02d}_orbit.mp4"
    json.dump({"ckpt": a.ckpt, "step": ck.get("step"), "w": a.w, "records": recs}, open(osp.join(a.out, "show.json"), "w"), indent=1)
    print("COND_SHOW_DONE", a.out)


if __name__ == "__main__":
    main()
