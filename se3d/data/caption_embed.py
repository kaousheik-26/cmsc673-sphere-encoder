"""CLIP ViT-L/14 text embeddings (projected, L2-normalised, 768-d) for object captions -> npz {names, emb} for SE3D --cond.
  python -m se3d.data.caption_embed --captions captions.json --out cond.npz   ({"<object dir basename>": "<caption>"})"""
import argparse, json
import numpy as np, torch
def main():
    p = argparse.ArgumentParser(); p.add_argument("--captions", required=True); p.add_argument("--out", required=True)
    p.add_argument("--model", default="openai/clip-vit-large-patch14"); p.add_argument("--batch", type=int, default=512)
    a = p.parse_args()
    from transformers import CLIPTextModelWithProjection, CLIPTokenizer
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = CLIPTokenizer.from_pretrained(a.model); te = CLIPTextModelWithProjection.from_pretrained(a.model).to(dev).eval()
    caps = json.load(open(a.captions)); names = sorted(caps); out = []
    with torch.no_grad():
        for i in range(0, len(names), a.batch):
            t = tok([caps[n] for n in names[i:i + a.batch]], padding="max_length", truncation=True, max_length=77, return_tensors="pt").to(dev)
            e = te(**t).text_embeds
            out.append(torch.nn.functional.normalize(e.float(), dim=-1).half().cpu())
            if i % (50 * a.batch) == 0: print(i, len(names), flush=True)
    np.savez(a.out, names=np.array(names), emb=torch.cat(out).numpy())
    print("EMB_DONE", a.out, len(names))
if __name__ == "__main__": main()
