"""Text match for caption-conditioned genlab rows (CPU): CLIP ViT-L/14 image embedding (mean of views 0/90/180/270 deg) vs the
CLIP text embedding of the caption used as the prompt (the 40 fixed test objects, genlab order). Prints CLIPScore (100*cos) and
R@1 = how often the right caption is the nearest of the 40. 'real' row = upper reference; unconditional rows = chance (R@1 2.5%)."""
import glob, json, os, random, sys
import numpy as np, torch, torch.nn.functional as F
os.environ.setdefault('HF_HOME', '/fs/nexus-projects/genwildsplat/vinayakg/hf_cache'); torch.set_num_threads(16)
from transformers import CLIPVisionModelWithProjection
G = '/fs/nexus-scratch/vinayakg/se3d/results/r5_sphere3d/genlab'; FV = [0, 3, 6, 9]
ROWS = sys.argv[1:] or ['base100k/real', 'fourier_h5/fh5_s10000__cfg_A'] + [f.split('/genlab/')[1][:-11] for f in sorted(set(glob.glob(f'{G}/*_cond/*/samples.pt') + glob.glob(f'{G}/*/*__cond_*/samples.pt')))]
S = json.load(open(os.environ.get('SPLIT', '/fs/nexus-scratch/vinayakg/se3d/data/r5_split_250.json')))
cz = np.load('/fs/nexus-projects/genwildsplat/vinayakg/se3d/cond_clipL.npz'); row = {n: i for i, n in enumerate(cz['names'])}
def texts(n):  # captions of the n test objects genlab used (same random.seed(0) call), in genlab order
    random.seed(0); names = [os.path.basename(d) for d in sorted(random.sample(S['test'], n))]
    return F.normalize(torch.from_numpy(cz['emb'][[row[k] for k in names]]).float(), dim=1)
vm = CLIPVisionModelWithProjection.from_pretrained('openai/clip-vit-large-patch14').eval()
mu = torch.tensor([0.48145466, 0.4578275, 0.40821073])[:, None, None]; sd = torch.tensor([0.26862954, 0.26130258, 0.27577711])[:, None, None]
@torch.no_grad()
def emb(x):  # [40,4,3,H,W] in [0,1]
    y = (F.interpolate(x.flatten(0, 1), size=224, mode='bicubic', antialias=True).clamp(0, 1) - mu) / sd
    e = F.normalize(torch.cat([vm(pixel_values=c).image_embeds for c in y.split(40)]), dim=1)
    return F.normalize(e.view(len(x), len(FV), -1).mean(1), dim=1)
for n in ROWS:
    cf = f'{G}/{n}/clip.json'
    if not os.path.exists(cf):
        x = torch.load(f'{G}/{n}/samples.pt')['x'][:, FV].float() / 255; N = len(x)
        I = torch.cat([emb(c) for c in x.split(40)]); s = I @ texts(N).T
        json.dump({'clipscore': float(100 * s.diag().mean()), 'r1': float((s.argmax(1) == torch.arange(N)).float().mean() * 100), 'n': N}, open(cf, 'w'))
    r = json.load(open(cf)); print(f'{n[:58]:58s} CLIPScore {r["clipscore"]:5.1f}  R@1 {r["r1"]:5.1f}% of {r.get("n", 40)}')
