"""
CLIP ViT-L/14 text embeddings for object captions, used as the SE3D `--cond` input.

Each caption is tokenised (77 tokens, padded/truncated), passed through the CLIP text
model with projection, L2-normalised and stored as float16 (768-d for ViT-L/14).
Objects are sorted by name.

Usage:
    python -m se3d.data.caption_embed --captions captions.json --out cond.npz
    captions.json: {"<object dir basename>": "<caption>", ...}

Output:
    <out> (.npz) with names [N] (str) and emb [N, D] (float16).
"""
import argparse
import json

import numpy as np
import torch


def build_parser():
    """Command line options."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--captions", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--model", default="openai/clip-vit-large-patch14")
    p.add_argument("--batch", type=int, default=512)
    return p


def embed_captions(caps, tok, te, batch, dev):
    """Embed a {name: caption} dict.

    tok: CLIP tokenizer; te: CLIPTextModelWithProjection (on `dev`, eval mode).
    Returns (names sorted, emb [N, D] float16 CPU tensor, L2-normalised rows).
    """
    names = sorted(caps)
    out = []
    with torch.no_grad():
        for i in range(0, len(names), batch):
            t = tok([caps[n] for n in names[i:i + batch]], padding="max_length", truncation=True,
                    max_length=77, return_tensors="pt").to(dev)
            e = te(**t).text_embeds
            out.append(torch.nn.functional.normalize(e.float(), dim=-1).half().cpu())
            if i % (50 * batch) == 0:
                print(i, len(names), flush=True)
    return names, torch.cat(out)


def main():
    """Embed every caption of --captions with CLIP and save names + embeddings to --out."""
    a = build_parser().parse_args()
    from transformers import CLIPTextModelWithProjection, CLIPTokenizer
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = CLIPTokenizer.from_pretrained(a.model)
    te = CLIPTextModelWithProjection.from_pretrained(a.model).to(dev).eval()
    caps = json.load(open(a.captions))
    names, emb = embed_captions(caps, tok, te, a.batch, dev)
    np.savez(a.out, names=np.array(names), emb=emb.numpy())
    print("EMB_DONE", a.out, len(names))


if __name__ == "__main__":
    main()
