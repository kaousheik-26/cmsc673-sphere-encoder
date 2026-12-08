"""
KID (x1000; unbiased MMD^2 with the cubic polynomial kernel, se3d/eval/kid.py) between the samples of every scoreboard
method and the 250 real held-out test objects, on the same DINOv3 features as the realism score (views 0/90/180/270 deg,
mean-pooled patch tokens; sample.realism_features). Runs on CPU. Real features and per-method results are cached
(real_test_feats.npy in --genlab, kid.json next to each samples.pt). Lower = closer to real objects.

Command line:
    python -m se3d.routes.r5_se3d.kid_dino [--genlab <scoreboard root>] [--split <split.json>]
"""
import argparse
import glob
import json
import os

import numpy as np
import torch

from se3d.eval.kid import kid
from se3d.routes.r5_se3d.sample import FV

GENLAB = "/fs/nexus-scratch/vinayakg/se3d/results/r5_sphere3d/genlab"


def kid_x1000(f_gen, f_ref):
    """KID x 1000 of two feature sets ([n, d] arrays or tensors), computed in float64."""
    return kid(torch.as_tensor(np.asarray(f_gen), dtype=torch.float64), torch.as_tensor(np.asarray(f_ref), dtype=torch.float64)) * 1000


def main(argv=None):
    """Compute (or read from cache) the KID of every scoreboard method against the real held-out objects and print a ranking."""
    p = argparse.ArgumentParser(description="DINO-feature KID of every scoreboard method vs the real held-out objects.")
    p.add_argument("--genlab", default=GENLAB, help="scoreboard root: <genlab>/<run>/<method>/samples.pt")
    p.add_argument("--split", default="/fs/nexus-scratch/vinayakg/se3d/data/r5_split_250.json")
    a = p.parse_args(argv)
    torch.set_num_threads(16)
    from se3d.routes.r5_se3d.data import LOW_RING, load_views
    from se3d.routes.r5_se3d.sample import realism_features
    from se3d.se2.wrapper import SE2
    se2 = SE2("large-fdlite-256", device="cpu")
    feat = lambda x: realism_features(se2, x).numpy()
    cache = f"{a.genlab}/real_test_feats.npy"
    if os.path.exists(cache):
        R = np.load(cache)
    else:
        test = json.load(open(a.split))["test"]
        R = np.concatenate([feat(torch.stack([load_views(d, [LOW_RING[i] for i in FV]) for d in test[i:i + 25]])) for i in range(0, len(test), 25)])
        np.save(cache, R)
    out = {}
    for f in sorted(glob.glob(f"{a.genlab}/*/*/samples.pt")):
        n = os.path.relpath(f, a.genlab).replace("/samples.pt", ""); kf = f.replace("samples.pt", "kid.json")
        if os.path.exists(kf):
            out[n] = json.load(open(kf))["kid"]; continue
        x = torch.load(f)["x"][:, FV].float() / 255
        v = float(kid_x1000(feat(x), R)); json.dump({"kid": v}, open(kf, "w")); out[n] = v
    for n, v in sorted(out.items(), key=lambda t: t[1]):
        print(f"{n[:60]:60s} KID {v:7.2f}")


if __name__ == "__main__":
    main()
