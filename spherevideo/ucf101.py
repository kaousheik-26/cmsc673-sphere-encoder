"""UCF-101 for latent frame prediction.

Two layers:
  1. pixels  - `list_clips`, `read_clip` (ffmpeg pipe, no temp files), `ClipDataset` for DataLoader workers.
  2. latents - `LatentStore`: per-class ragged fp16 cache written by scripts/ucf101_encode.py, loaded onto the
               GPU, with vectorised window sampling for training and fixed windows for evaluation.

Splits follow the official lists (split 1 by default: test = groups 01-07). Validation is carved out of the
official train side by *group* (default groups 08-10), so no actor/background is shared across train/val/test.
Clips are never dropped for being short: they are stored at their true length and windows respect it.
"""
import json
import os
import os.path as osp
import re
import subprocess

import numpy as np
import torch

GROUP_RE = re.compile(r"v_(?P<cls>.+)_g(?P<g>\d+)_c(?P<c>\d+)\.(avi|mp4)$")


def parse_name(rel: str) -> dict:
    m = GROUP_RE.search(osp.basename(rel))
    if not m:
        raise ValueError(rel)
    return {"rel": rel, "cls": rel.split("/")[0], "group": int(m["g"]), "clip": int(m["c"])}


def list_clips(root: str, classes=None) -> list:
    """All clips under root/UCF-101 (optionally only `classes`), sorted, with class/group/clip parsed."""
    vid = osp.join(root, "UCF-101")
    names = sorted(os.listdir(vid)) if not classes else list(classes)
    out = []
    for c in names:
        for f in sorted(os.listdir(osp.join(vid, c))):
            if f.endswith((".avi", ".mp4")):
                out.append(parse_name(f"{c}/{f}"))
    return out


def official_split(root: str, split: int = 1) -> dict:
    """rel path -> 'train' | 'test' from ucfTrainTestlist/{train,test}list0{split}.txt."""
    d = osp.join(root, "ucfTrainTestlist")
    lab = {}
    for name, tag in ((f"trainlist0{split}.txt", "train"), (f"testlist0{split}.txt", "test")):
        for line in open(osp.join(d, name)):
            line = line.strip()
            if line:
                lab[line.split()[0]] = tag
    return lab


def assign_split(clips, root: str, split: int = 1, val_groups=(8, 9, 10)) -> list:
    sm = osp.join(root, "split_map.json")  # non-UCF clip sets (e.g. Wan generator clips): explicit rel -> split
    if osp.exists(sm):
        m = json.load(open(sm))
        return [m[c["rel"]] for c in clips]
    lab = official_split(root, split)
    out = []
    for c in clips:
        s = lab.get(c["rel"])
        if s is None:
            raise KeyError(f"{c['rel']} not in split {split} lists")
        if s == "train" and c["group"] in val_groups:
            s = "val"
        out.append(s)
    return out


def read_clip(path: str, fps: float, size: int, max_frames: int = 0) -> torch.Tensor:
    """Decode a video at `fps`, short side -> size (bicubic), centre crop size x size. uint8 [T, 3, size, size]."""
    vf = f"fps={fps},scale={size}:{size}:force_original_aspect_ratio=increase:flags=bicubic,crop={size}:{size}"
    cmd = ["ffmpeg", "-v", "error", "-nostdin", "-threads", "1", "-i", path, "-vf", vf]
    if max_frames:
        cmd += ["-frames:v", str(max_frames)]
    cmd += ["-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    buf = subprocess.run(cmd, check=True, capture_output=True).stdout
    a = np.frombuffer(buf, dtype=np.uint8)
    n = a.size // (size * size * 3)
    if n == 0:
        raise RuntimeError(f"no frames decoded from {path}")
    return torch.from_numpy(a[: n * size * size * 3].reshape(n, size, size, 3).copy()).permute(0, 3, 1, 2)


def to_unit(x_u8: torch.Tensor) -> torch.Tensor:
    """uint8 [.., 3, H, W] -> float in [-1, 1] (same convention as spherevideo.clips.to_tensor)."""
    return x_u8.float() / 127.5 - 1.0


class ClipDataset(torch.utils.data.Dataset):
    """Pixel clips for DataLoader workers (ffmpeg runs in the worker). Returns (uint8 [T,3,S,S], meta)."""

    def __init__(self, root, clips, fps=8.0, size=256, max_frames=0):
        self.root, self.clips, self.fps, self.size, self.max_frames = root, clips, fps, size, max_frames

    def __len__(self):
        return len(self.clips)

    def __getitem__(self, i):
        c = self.clips[i]
        return read_clip(osp.join(self.root, "UCF-101", c["rel"]), self.fps, self.size, self.max_frames), c


# ----------------------------------------------------------------------------------------------- latent cache

def cache_dir(base: str, cls: str) -> str:
    return osp.join(base, cls)


def load_class_cache(base: str, cls: str):
    d = cache_dir(base, cls)
    idx = json.load(open(osp.join(d, "index.json")))
    F = idx["n_frames"]
    shape = (F, *idx["latent_shape"])
    mm = np.memmap(osp.join(d, "latents.f16"), dtype=np.float16, mode="r", shape=shape)
    return mm, idx


class LatentStore:
    """All frames of the requested classes as one fp16 tensor (GPU by default) + a clip table.

    Clip table rows (one per stored *view*; view 1 = horizontal flip): start, length, split id, clip id, flip, class id.
    """

    SPLITS = ("train", "val", "test")

    def __init__(self, base, classes, root, split=1, val_groups=(8, 9, 10), device="cuda"):
        chunks, rows, self.meta = [], [], []
        self.classes = list(classes)
        off = 0
        for ci, cls in enumerate(classes):
            mm, idx = load_class_cache(base, cls)
            self.fps, self.latent_shape = idx["fps"], tuple(idx["latent_shape"])
            chunks.append(mm)  # memmap; copied class by class into one preallocated tensor below
            clips = [parse_name(c["rel"]) for c in idx["clips"]]
            splits = assign_split(clips, root, split, val_groups)
            for c, s in zip(idx["clips"], splits):
                cid = len(self.meta)
                self.meta.append({"rel": c["rel"], "cls": cls, "split": s, "length": c["length"]})
                for v, st in enumerate(c["starts"]):
                    rows.append((off + st, c["length"], self.SPLITS.index(s), cid, v, ci))
            off += mm.shape[0]
        self.Z = torch.empty((off, *chunks[0].shape[1:]), dtype=torch.float16, device=device)
        o = 0
        for mm in chunks:  # one class at a time: peak host memory ~ one class, not the whole corpus
            self.Z[o:o + mm.shape[0]].copy_(torch.from_numpy(np.array(mm, dtype=np.float16)))
            o += mm.shape[0]
        self.device = torch.device(device)
        self.rows = torch.tensor(rows, dtype=torch.long, device=device)

    def views(self, split: str, flip: bool):
        r = self.rows[self.rows[:, 2] == self.SPLITS.index(split)]
        return r if flip else r[r[:, 4] == 0]

    def n_clips(self, split):
        return int(self.views(split, False).shape[0])

    def sampler(self, split, horizon, batch_size, flip=True, seed=0, min_len=2):
        """Infinite generator of (z_src, z_tgt, k, class_id): k uniform in [1, min(H, len-1)], start uniform."""
        r = self.views(split, flip)
        r = r[r[:, 1] >= min_len]
        g = torch.Generator(device=self.device).manual_seed(seed)
        H = horizon
        while True:
            i = torch.randint(0, r.shape[0], (batch_size,), device=self.device, generator=g)
            st, ln = r[i, 0], r[i, 1]
            kmax = (ln - 1).clamp(max=H)
            k = 1 + (torch.rand(batch_size, device=self.device, generator=g) * kmax).long().clamp(max=kmax - 1)
            s = (torch.rand(batch_size, device=self.device, generator=g) * (ln - k)).long().clamp(max=ln - k - 1)
            yield self.Z[st + s].float(), self.Z[st + s + k].float(), k, r[i, 5]

    @torch.no_grad()
    def class_means(self, split="train", flip=True):
        """Spherified mean latent per class over all frames of `split` views: [C, *latent_shape]."""
        from halfsphere.geometry import f
        r = self.views(split, flip)
        out = []
        for ci in range(len(self.classes)):
            rc = r[r[:, 5] == ci]
            acc = torch.zeros(self.latent_shape, device=self.device, dtype=torch.float64)
            n = 0
            for st, ln in rc[:, :2].tolist():
                acc += self.Z[st:st + ln].double().sum(0)
                n += ln
            out.append(f((acc / max(n, 1)).float()[None])[0])
        return torch.stack(out)

    def eval_windows(self, split, horizon, start_every_s=0.0):
        """Fixed (clip-view row, start) windows: start 0 always, plus every `start_every_s` seconds if > 0.

        A window keeps every horizon k with start+k < length (short clips contribute their valid k only).
        """
        r = self.views(split, False)
        out = []
        step = int(round(start_every_s * self.fps)) if start_every_s > 0 else 0
        for row in r.tolist():
            st, ln = row[0], row[1]
            starts = [0] + (list(range(step, ln - 1, step)) if step else [])
            for s in starts:
                if s < ln - 1:
                    out.append((st + s, min(horizon, ln - 1 - s), row[3]))
        return out
