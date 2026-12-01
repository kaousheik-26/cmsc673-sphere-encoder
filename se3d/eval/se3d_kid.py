"""KID (x1000, unbiased, cubic kernel) between each genlab method's 40 samples and the 250 real test objects, on the same DINOv3
features as the realism score (4 views, mean-pooled patch tokens). CPU. Caches real features."""
import glob, json, os, sys
import numpy as np, torch, torch.nn.functional as F
torch.set_num_threads(16)
from se3d.routes.r5_sphere3d import load_views
from se3d.se2.wrapper import SE2
G = '/fs/nexus-scratch/vinayakg/se3d/results/r5_sphere3d/genlab'; FV = [0, 3, 6, 9]; VIEWS = list(range(27, 39))
se2 = SE2('large-fdlite-256', device='cpu')
@torch.no_grad()
def feat(x):  # [N,4,3,H,W] in [0,1]
    N = x.shape[0]; t = torch.cat([se2.encode_tokens(c * 2 - 1).mean(1) for c in x.flatten(0, 1).split(32)])
    return F.normalize(F.normalize(t, dim=1).view(N, 4, -1).mean(1), dim=1).numpy()
def kid(a, b):
    d = a.shape[1]; k = lambda x, y: (x @ y.T / d + 1) ** 3
    m, n = len(a), len(b); kxx, kyy, kxy = k(a, a), k(b, b), k(a, b)
    return ((kxx.sum() - np.trace(kxx)) / (m * (m - 1)) + (kyy.sum() - np.trace(kyy)) / (n * (n - 1)) - 2 * kxy.mean()) * 1000
cache = f'{G}/real_test_feats.npy'
if os.path.exists(cache): R = np.load(cache)
else:
    S = json.load(open('/fs/nexus-scratch/vinayakg/se3d/data/r5_split_250.json'))
    R = np.concatenate([feat(torch.stack([load_views(d, [VIEWS[i] for i in FV]) for d in S['test'][i:i + 25]])) for i in range(0, 250, 25)]); np.save(cache, R)
out = {}
for f in sorted(glob.glob(f'{G}/*/*/samples.pt')):
    n = f.split('/genlab/')[1].replace('/samples.pt', ''); kf = f.replace('samples.pt', 'kid.json')
    if os.path.exists(kf): out[n] = json.load(open(kf))['kid']; continue
    x = torch.load(f)['x'][:, FV].float() / 255
    v = float(kid(feat(x), R)); json.dump({'kid': v}, open(kf, 'w')); out[n] = v
for n, v in sorted(out.items(), key=lambda t: t[1]): print(f'{n[:60]:60s} KID {v:7.2f}')
