"""
SE3D data: G-Objaverse object folders, ring views, and the held-out test split.

Each object folder holds the G-Objaverse renders `00.png` .. `39.png` (RGBA, 256 x 256) and `cameras.json`.
SE3D uses the 12 "low ring" views 27..38 (one every 30 deg of azimuth at the same height). Views are composited on a
white background and returned in [0, 1].

Usage (import):
    from se3d.routes.r5_se3d.data import LOW_RING, Objects, load_views
    x = load_views("/path/to/object_dir", LOW_RING)        # [12, 3, 256, 256] float in [0, 1]
    ds = Objects(list_of_object_dirs, LOW_RING)             # torch Dataset -> [12, 3, 256, 256] per object

The test split (`make_split`, called by `train.py --make_split split.json`) picks the object nearest to each of
--n_test k-means centres of SE2 features, so the held-out objects cover the data distribution.
"""
import json
import os
import os.path as osp
import random

import numpy as np
import torch
import torch.nn.functional as F

OBJ_ROOT = "/fs/nexus-scratch/vinayakg/se3d/data/objaverse_ccby"  # default root for relative object names
RING = list(range(0, 24, 3))  # upper ring of G-Objaverse (8 views, 45 deg apart); used by the first overfit tests
LOW_RING = list(range(27, 39))  # the 12 low-ring views used by every SE3D model (view 27 = azimuth 0, 30 deg apart)


def obj_dir(o):
    """Object name or path -> absolute object folder (relative names are resolved under OBJ_ROOT)."""
    return o if osp.isabs(o) else osp.join(OBJ_ROOT, o)


def load_views(d, views):
    """Load views `views` (G-Objaverse view ids) of object folder d -> [len(views), 3, 256, 256] float in [0, 1],
    alpha-composited on white (CPU tensor)."""
    from PIL import Image
    ims = []
    for v in views:
        a = np.asarray(Image.open(osp.join(d, f"{v:02d}.png")).convert("RGBA")).astype(np.float32) / 255
        ims.append(a[..., :3] * a[..., 3:] + (1 - a[..., 3:]))  # composite on white
    return torch.from_numpy(np.stack(ims)).permute(0, 3, 1, 2).contiguous()


class Objects(torch.utils.data.Dataset):
    """Dataset of objects: item i = the `views` of object folder dirs[i] ([V, 3, H, W]), plus i when ret_idx=True
    (used to look up the object's caption embedding)."""

    def __init__(self, dirs, views, ret_idx=False):
        """dirs: object folders; views: G-Objaverse view ids to load; ret_idx: also return the item index."""
        self.dirs, self.views, self.ret_idx = dirs, views, ret_idx

    def __len__(self):
        """Number of objects."""
        return len(self.dirs)

    def __getitem__(self, i):
        """Views of object i [V, 3, H, W] in [0, 1] (and i when ret_idx)."""
        x = load_views(self.dirs[i], self.views)
        return (x, i) if self.ret_idx else x


def merge_train_list(train, test, extra):
    """Split's training objects + extra object dirs (e.g. the large download). Extra entries that are empty or already
    in train or test are skipped, so test objects stay held out. Order: split train first, then extra in file order."""
    seen = set(train) | set(test)
    return train + [l for l in extra if l and l not in seen]


def heldout_objects(test, n):
    """The fixed list of n held-out test objects used by every SE3D evaluation (scoreboard, captions, text match):
    random.seed(0) then sorted(random.sample(test, n)). Drawn once; item i of a scoreboard row = object i of this list."""
    random.seed(0)
    return sorted(random.sample(test, n))


def caption_embeddings(cz, names):
    """Caption embeddings [len(names), D] (float32 tensor) of object basenames `names` from a caption npz
    (keys "names", "emb"; made by se3d/data/caption_embed.py). cz: path or an already loaded npz."""
    cz = np.load(cz) if isinstance(cz, str) else cz
    row = {n: i for i, n in enumerate(cz["names"])}
    return torch.from_numpy(np.asarray(cz["emb"])[[row[n] for n in names]]).float()


def kmeans_split(X, n_test, iters=50, seed=0):
    """Cosine k-means on unit feature rows X [N, D] -> sorted indices of the n_test test items: for each centre, the
    nearest item not taken yet. Deterministic for a given seed."""
    g = torch.Generator(device=X.device).manual_seed(seed)
    C = X[torch.randperm(len(X), device=X.device, generator=g)[:n_test]].clone()
    for _ in range(iters):
        lab = (X @ C.T).argmax(1)
        for k in range(n_test):
            if (lab == k).any():
                C[k] = F.normalize(X[lab == k].mean(0), dim=0)
    test_i, taken = [], set()
    for k in range(n_test):  # nearest unused object to each centre
        for i in (X @ C[k]).argsort(descending=True).tolist():
            if i not in taken:
                taken.add(i); test_i.append(i); break
    return sorted(test_i)


def make_split(a, se2):
    """Write the train/test split json `a.make_split` from the objects listed in `a.obj_list` (CLI options of train.py):
    test objects = nearest object to each of `a.n_test` k-means centres of SE2 features (views 0 and 6); also saves
    a contact sheet of the test objects next to the json."""
    from torchvision.utils import save_image
    L = [obj_dir(l.strip()) for l in open(a.obj_list) if l.strip()]
    need = {"cameras.json"} | {f"{v:02d}.png" for v in range(40)}
    ok = [d for d in L if osp.isdir(d) and need <= set(os.listdir(d))]
    print(f"{len(L)} listed, {len(ok)} with cameras.json + all 40 views", flush=True)
    dl = torch.utils.data.DataLoader(Objects(ok, [0, 6]), batch_size=32, num_workers=a.workers)
    feats = []
    with torch.no_grad():
        for x in dl:
            z = se2.encode(x.flatten(0, 1).cuda() * 2 - 1).view(x.shape[0], 2, 256, 384)
            feats.append(torch.cat([z.mean(2), z.std(2)], 2).flatten(1).cpu())
    X = F.normalize(torch.cat(feats).cuda(), dim=1)
    taken = set(kmeans_split(X, a.n_test))
    test = sorted(ok[i] for i in taken)
    train = [d for i, d in enumerate(ok) if i not in taken]
    assert len(test) == a.n_test and not set(test) & set(train)
    json.dump({"test": test, "train": train, "note": f"{len(ok)} usable objects; test = nearest object to each of {a.n_test} k-means centres of SE2 features"},
              open(a.make_split, "w"), indent=0)
    sheet = torch.stack([load_views(d, [0])[0] for d in test])
    save_image(F.interpolate(sheet, size=96, mode="area"), a.make_split.replace(".json", "_test_sheet.jpg"), nrow=25, padding=1, pad_value=1)
    print(f"SPLIT_OK train {len(train)} test {len(test)} -> {a.make_split}", flush=True)
