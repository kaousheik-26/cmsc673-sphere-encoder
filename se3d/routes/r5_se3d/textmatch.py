"""
Text match of caption-conditioned scoreboard rows (CPU): CLIP ViT-L/14 image embedding (mean of views 0/90/180/270 deg)
vs the CLIP text embedding of the caption used as the prompt (the n held-out test objects, scoreboard order).
  CLIPScore = 100 * cosine(image, own caption)
  R@1       = how often the own caption is the nearest of all n captions (chance = 1/n)
The 'real' row is the upper reference; unconditional rows sit at chance.

Command line (rows are folders relative to --genlab; results are cached in <row>/clip.json):
    python -m se3d.routes.r5_se3d.textmatch clean2000/clean60k_newdec__cond_3_A base100k/real
"""
import argparse
import glob
import json
import os

import numpy as np
import torch
import torch.nn.functional as F

from se3d.routes.r5_se3d.sample import FV

GENLAB = "/fs/nexus-scratch/vinayakg/se3d/results/r5_sphere3d/genlab"
CLIP_MEAN = torch.tensor([0.48145466, 0.4578275, 0.40821073])[:, None, None]
CLIP_STD = torch.tensor([0.26862954, 0.26130258, 0.27577711])[:, None, None]


def load_clip_vision():
    """CLIP ViT-L/14 image tower (the same model family as the caption embeddings)."""
    from transformers import CLIPVisionModelWithProjection
    return CLIPVisionModelWithProjection.from_pretrained("openai/clip-vit-large-patch14").eval()


@torch.no_grad()
def clip_image_embed(vm, x, batch=40):
    """x [N, V, 3, H, W] in [0, 1] -> [N, D] unit vectors: CLIP image embedding per view (224 px), normalised,
    averaged over the V views, normalised again."""
    y = (F.interpolate(x.flatten(0, 1), size=224, mode="bicubic", antialias=True).clamp(0, 1) - CLIP_MEAN) / CLIP_STD
    e = F.normalize(torch.cat([vm(pixel_values=c).image_embeds for c in y.split(batch)]), dim=1)
    return F.normalize(e.view(len(x), x.shape[1], -1).mean(1), dim=1)


def retrieval_scores(I, T):
    """I [N, D] image and T [N, D] text unit embeddings, row i <-> caption i ->
    (CLIPScore = 100 * mean own cosine, R@1 % = share of rows whose own caption is the nearest, similarity matrix)."""
    s = I @ T.T
    return float(100 * s.diag().mean()), float((s.argmax(1) == torch.arange(len(s))).float().mean() * 100), s


def heldout_text(cond, split, n):
    """Unit caption embeddings [n, D] of the n held-out test objects, in scoreboard order."""
    from se3d.routes.r5_se3d.data import caption_embeddings, heldout_objects
    names = [os.path.basename(d) for d in heldout_objects(json.load(open(split))["test"], n)]
    return F.normalize(caption_embeddings(cond, names), dim=1)


def main(argv=None):
    """Compute (or read from cache) CLIPScore and R@1 of each caption row and print them."""
    p = argparse.ArgumentParser(description="CLIPScore + R@1 of caption-conditioned scoreboard rows.")
    p.add_argument("rows", nargs="*", help="row folders relative to --genlab (default: every caption row)")
    p.add_argument("--genlab", default=GENLAB)
    p.add_argument("--split", default="/fs/nexus-scratch/vinayakg/se3d/data/r5_split_250.json")
    p.add_argument("--cond", default="/fs/nexus-projects/genwildsplat/vinayakg/se3d/cond_clipL.npz")
    a = p.parse_args(argv)
    torch.set_num_threads(16)
    G = a.genlab
    rows = a.rows or [os.path.relpath(f, G)[:-11] for f in sorted(set(glob.glob(f"{G}/*_cond/*/samples.pt") + glob.glob(f"{G}/*/*__cond_*/samples.pt")))]
    vm = load_clip_vision()
    for n in rows:
        cf = f"{G}/{n}/clip.json"
        if not os.path.exists(cf):
            x = torch.load(f"{G}/{n}/samples.pt")["x"][:, FV].float() / 255
            cs, r1, _ = retrieval_scores(clip_image_embed(vm, x), heldout_text(a.cond, a.split, len(x)))
            json.dump({"clipscore": cs, "r1": r1, "n": len(x)}, open(cf, "w"))
        r = json.load(open(cf)); print(f"{n[:58]:58s} CLIPScore {r['clipscore']:5.1f}  R@1 {r['r1']:5.1f}% of {r.get('n', 40)}")


if __name__ == "__main__":
    main()
