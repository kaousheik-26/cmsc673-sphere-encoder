"""Pick the best 20 generations of a 200-sample genlab caption row: must be realistic (DINO) and CLIP must rank its own caption
first of the 200; among those, lowest GS held-out LPIPS (most 3D-consistent). Writes best20.json (index, seed, caption, scores)."""
import json, os, random, sys
import numpy as np, torch, torch.nn.functional as F
os.environ.setdefault('HF_HOME', '/fs/nexus-projects/genwildsplat/vinayakg/hf_cache'); torch.set_num_threads(16)
from transformers import CLIPVisionModelWithProjection
D = sys.argv[1]; N = 20
S = json.load(open(os.environ.get('SPLIT', '/fs/nexus-scratch/vinayakg/se3d/data/r5_split_250.json'))); NN = int(os.environ.get('NN', '200')); random.seed(0); names = [os.path.basename(d) for d in sorted(random.sample(S['test'], NN))]
cz = np.load('/fs/nexus-projects/genwildsplat/vinayakg/se3d/cond_clipL.npz'); row = {n: i for i, n in enumerate(cz['names'])}
T = F.normalize(torch.from_numpy(cz['emb'][[row[n] for n in names]]).float(), dim=1)
caps = json.load(open('/fs/nexus-projects/genwildsplat/vinayakg/se3d/objaverse_lowring_captions.json'))
vm = CLIPVisionModelWithProjection.from_pretrained('openai/clip-vit-large-patch14').eval()
mu = torch.tensor([0.48145466, 0.4578275, 0.40821073])[:, None, None]; sd = torch.tensor([0.26862954, 0.26130258, 0.27577711])[:, None, None]
x = torch.load(f'{D}/samples.pt')['x'][:, [0, 3, 6, 9]].float() / 255
with torch.no_grad():
    I = []
    for c in x.split(20):
        y = (F.interpolate(c.flatten(0, 1), size=224, mode='bicubic', antialias=True).clamp(0, 1) - mu) / sd
        I.append(F.normalize(F.normalize(vm(pixel_values=y).image_embeds, dim=1).view(len(c), 4, -1).mean(1), dim=1))
    I = torch.cat(I)
s = I @ T.T; top1 = (s.argmax(1) == torch.arange(len(s))); own = s.diag()
o = json.load(open(f'{D}/eval.json'))['objects']
rows = [{"i": i, "seed": o[i]["seed"], "obj": names[i], "caption": caps[names[i]], "clip": float(own[i]), "top1": bool(top1[i]),
         "realistic": o[i]["realistic"], "heldout_lpips": o[i]["heldout_lpips"], "fg": o[i]["fg"]} for i in range(len(o))]
ok = [r for r in rows if r["realistic"] and r["top1"] and r["fg"] > 0.02]
best = sorted(ok, key=lambda r: r["heldout_lpips"])[:N]
print(f"{len(ok)} of {len(rows)} pass (realistic + right caption first); best {len(best)} held-out LPIPS {np.mean([r['heldout_lpips'] for r in best]):.3f} "
      f"(all 200: {np.mean([r['heldout_lpips'] for r in rows]):.3f})")
json.dump({"source": D, "rule": "realistic AND CLIP top-1 of all prompts AND fg>0.02, then lowest GS held-out LPIPS", "n_pass": len(ok), "best": best},
          open(f'{D}/best20.json', 'w'), indent=1)
for r in best: print(r["i"], round(r["heldout_lpips"], 3), round(r["clip"], 3), r["caption"][:70])
