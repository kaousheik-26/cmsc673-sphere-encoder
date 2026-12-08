"""
Large object set for the latent search: G-Objaverse renders (MIT; 40 views/object @512, per-view
camera json) restricted to the CC-BY (+CC0) subset of Objaverse (ODC-By;
license per object from allenai/objaverse metadata).

Steps
  licenses : map G-Objaverse index -> Objaverse uid -> license; write
             objaverse_ccby_order.json = CC-BY/CC0 indices in a fixed shuffled
             order (seed 0), so the first 1K / 10K / 30K form nested sets.
  download : for objects [start, end) of that order, fetch the 40 views (png +
             json) in memory, downscale to 256 RGBA, convert cameras to OpenCV
             w2c + K, write <out>/<gidx_with_underscore>/{NN.png, cameras.json}.
             Nothing at 512 px is stored.
G-Objaverse camera json: "origin" = camera centre, "x","y","z" = camera axes in
world (x right, y down, z forward: OpenCV), x_fov/y_fov in radians.

Usage:
    python -m se3d.data.prep_objaverse licenses
    python -m se3d.data.prep_objaverse download --start 0 --end 1000 [--views 27-38] [--min_free_gb 50]

Outputs:
    <META>/objaverse_ccby_order.json  {"order": [gidx...], "license_counts", "kept_licenses"}
    <out>/<gidx with "/" -> "_">/{NN.png (256 RGBA), cameras.json}
"""
import argparse
import concurrent.futures as cf
import gzip
import io
import json
import os
import os.path as osp
import random
import shutil
import threading
import time

import numpy as np
import requests
from PIL import Image

META = "/fs/nexus-scratch/vinayakg/se3d/data/gobjaverse_meta"
OUT = "/fs/nexus-scratch/vinayakg/se3d/data/objaverse_ccby"
OSS = "https://virutalbuy-public.oss-cn-hangzhou.aliyuncs.com/share/aigc3d/objaverse"
HF = "https://huggingface.co/datasets/allenai/objaverse/resolve/main/metadata"
KEEP = {"by", "cc0"}


_TL = threading.local()


class Missing(Exception):
    """The server answered 404: the file does not exist (not retried)."""


def fetch(url, tries=4, headers=None):
    """GET `url` and return the body bytes; retries other errors `tries` times, raises Missing on 404."""
    # one keep-alive session per thread: halves the ~2 s/request latency to the OSS bucket
    if not hasattr(_TL, "s"):
        _TL.s = requests.Session()
    for t in range(tries):
        try:
            r = _TL.s.get(url, headers=headers or {}, timeout=60)
            if r.status_code == 404:
                raise Missing(url)
            r.raise_for_status()
            return r.content
        except Missing:
            raise
        except Exception:
            if t == tries - 1:
                raise
            time.sleep(1 + 2 * t)


def ccby_order(idx2uid, lic):
    """Select the kept-license objects in a fixed shuffled order.

    idx2uid: {gidx: "<shard>/<uid>.glb"}; lic: {uid: license or None}.
    Returns (order, counts): gidx with a license in KEEP, sorted then shuffled with
    random.Random(0) (so prefixes form nested subsets), and {license: n_objects}.
    """
    keep = []
    counts = {}
    for gidx, path in idx2uid.items():
        uid = osp.splitext(path.split("/")[1])[0]
        l = lic.get(uid)
        counts[l] = counts.get(l, 0) + 1
        if l in KEEP:
            keep.append(gidx)
    keep.sort()
    random.Random(0).shuffle(keep)
    return keep, counts


def licenses():
    """Step `licenses`: fetch Objaverse license metadata (needs a HF token) and write objaverse_ccby_order.json."""
    idx2uid = json.load(open(osp.join(META, "gobjaverse_280k_index_to_objaverse.json")))
    shards = sorted(set(v.split("/")[0] for v in idx2uid.values()))
    tok = open(osp.expanduser("~/.cache/huggingface/token")).read().strip()
    lic = {}

    def one(sh):
        """License of every uid in metadata shard `sh` -> {uid: license}; the shard file is cached in META."""
        p = osp.join(META, f"{sh}.json.gz")
        if not osp.exists(p):
            data = fetch(f"{HF}/{sh}.json.gz", headers={"Authorization": f"Bearer {tok}"})
            open(p, "wb").write(data)
        d = json.load(gzip.open(p))
        return {u: v.get("license") for u, v in d.items()}

    with cf.ThreadPoolExecutor(16) as ex:
        for m in ex.map(one, shards):
            lic.update(m)
    keep, counts = ccby_order(idx2uid, lic)
    json.dump({"order": keep, "license_counts": counts, "kept_licenses": sorted(KEEP)},
              open(osp.join(META, "objaverse_ccby_order.json"), "w"))
    print("license counts", counts, "kept", len(keep))


def camera(js, size=256):
    """G-Objaverse camera json -> (w2c 4x4 OpenCV, K 3x3) for a size x size image."""
    # The camera axes in world are the rows of the w2c rotation; t = -R c
    R = np.stack([js["x"], js["y"], js["z"]], 0).astype(np.float64)
    c = np.array(js["origin"], dtype=np.float64)
    w2c = np.eye(4)
    w2c[:3, :3] = R
    w2c[:3, 3] = -R @ c
    # Focal length in pixels from the field of view; principal point at the image centre
    fx = 0.5 * size / np.tan(js["x_fov"] / 2)
    fy = 0.5 * size / np.tan(js["y_fov"] / 2)
    K = np.array([[fx, 0, size / 2], [0, fy, size / 2], [0, 0, 1.0]])
    return w2c, K


def _one_view(gidx, v, od, size):
    """Fetch view v of one object, save it downscaled; returns a frame dict, "missing" or None (error)."""
    b = f"{OSS}/{gidx}/campos_512_v4/{v:05d}/{v:05d}"
    try:
        png = fetch(b + ".png")
        js = json.loads(fetch(b + ".json"))
    except Missing:
        return "missing"
    except Exception:
        return None
    im = Image.open(io.BytesIO(png)).convert("RGBA").resize((size, size), Image.LANCZOS)
    im.save(osp.join(od, f"{v:02d}.png"), optimize=True)
    w2c, K = camera(js, size)
    return {"file": f"{v:02d}.png", "view": v, "w2c": w2c.tolist(), "K": K.tolist(),
            "scale": js.get("scale"), "offset": js.get("offset"), "bbox": js.get("bbox")}


# One shared thread pool for view downloads of all objects (the work is network-bound, not CPU-bound)
VIEW_POOL = cf.ThreadPoolExecutor(96)


def download_object(gidx, out, size=256, views=range(40), need=20, min_free_gb=0):
    """Download the views of one object into <out>/<gidx with "_">.

    Returns "skip" (already complete), "nospace", "ok", or "missing"/"fail" when fewer
    than `need` views arrived (cameras.json is then not written).
    """
    od = osp.join(out, gidx.replace("/", "_"))
    if osp.exists(osp.join(od, "cameras.json")):
        return "skip"
    if shutil.disk_usage(out).free < min_free_gb * 2**30:
        return "nospace"
    # Fetch all views in parallel; keep only the views that arrived
    os.makedirs(od, exist_ok=True)
    res = list(VIEW_POOL.map(lambda v: _one_view(gidx, v, od, size), views))
    frames = [f for f in res if isinstance(f, dict)]
    if len(frames) < need:
        r = "missing" if "missing" in res else "fail"
        print(f"FAILED {gidx} {r} {len(frames)}/{len(views)}", flush=True)
        return r
    tmp = osp.join(od, "cameras.json.tmp")
    json.dump({"gidx": gidx, "frames": frames, "width": size, "height": size,
               "convention": "opencv_w2c", "source": "G-Objaverse campos_512_v4 (downscaled)"},
              open(tmp, "w"))
    os.replace(tmp, osp.join(od, "cameras.json"))  # atomic: cameras.json present = object complete
    return "ok"


def parse_views(spec):
    """--views value -> (views, need). None: all 40 views, 20 required; "a-b": views a..b, all required."""
    views, need = range(40), 20
    if spec:
        a, b = map(int, spec.split("-"))
        views = range(a, b + 1)
        need = len(views)
    return views, need


def main():
    """Run one step: `licenses` (build the CC-BY order) or `download` (fetch objects [start, end) of that order)."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["licenses", "download"])
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--end", type=int, default=1000)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--out", default=OUT)
    p.add_argument("--min_free_gb", type=float, default=0, help="stop writing when the out disk has less free space")
    p.add_argument("--views", default=None, help="e.g. 27-38: fetch only these views, all required (default: all 40, half required)")
    args = p.parse_args()
    if args.step == "licenses":
        licenses()
        return
    # Download step: objects [start, end) of the fixed order, several objects at a time; print counts every 200
    views, need = parse_views(args.views)
    order = json.load(open(osp.join(META, "objaverse_ccby_order.json")))["order"][args.start:args.end]
    os.makedirs(args.out, exist_ok=True)
    t0, stats = time.time(), {}
    with cf.ThreadPoolExecutor(args.workers) as ex:
        for i, r in enumerate(ex.map(lambda g: download_object(g, args.out, views=views, need=need, min_free_gb=args.min_free_gb), order)):
            stats[r] = stats.get(r, 0) + 1
            if (i + 1) % 200 == 0:
                print(f"{i + 1}/{len(order)} {stats} {time.time() - t0:.0f}s", flush=True)
    print("OBJAVERSE_DONE", stats, f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
