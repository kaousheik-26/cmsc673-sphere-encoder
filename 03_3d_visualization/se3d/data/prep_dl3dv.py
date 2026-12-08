"""
DL3DV -> 256x256 training frames for R4, small enough to keep 1,000+ scenes (~7 MB each).
Same resize + centre crop as LVSM (se3d/routes/r4_lvsm/data.py:load_scene).
Per scene: <out>/<bucket>/<id>/NNNNN.jpg (quality 95) + cams.json {"K": [fx, fy, cx, cy] after
the crop, "c2w": [N][4][4] OpenCV axes, raw COLMAP scale, "stride": k}.
Source: the local DL3DV subset when the scene is there, else the DL3DV-ALL-480P zip from
Hugging Face, unpacked in a temporary directory on the node's local disk.
Scene order (stage N trains on the first N): local subset (sorted), then the remaining
scenes by bucket 1K, 2K, ... (sorted). Written once to <out>/scenes.txt.

Usage (CPU only; shard the scene list over several jobs with --shard / --nshards):

    python -m se3d.data.prep_dl3dv --n 10000 --stride 2 --shard 0 --nshards 8 [--out <dir>]

A scene is complete when its cams.json exists (written last), so the script can be re-run to resume.
It stops when less than 50 GB is free on the output disk.
"""
import argparse
import json
import os
import os.path as osp
import shutil
import tempfile
import zipfile

from huggingface_hub import HfApi, hf_hub_download
from PIL import Image

from se3d.routes.r4_lvsm.data import DL3DV_ROOT, list_scenes, load_scene

REPO = "DL3DV/DL3DV-ALL-480P"
OUT = "/fs/nexus-projects/genwildsplat/vinayakg/se3d/dl3dv256"


def order_scenes(local, remote_files):
    """Fixed scene order: local scenes (as given), then every other '<bucket>/<id>.zip' of the remote repo, sorted by
    bucket number (1K, 2K, ...) and then by name. remote_files: the repo's file names (non-zip files are ignored)."""
    remote = sorted((f[:-4] for f in remote_files if f.endswith(".zip")),
                    key=lambda s: (int(s.split("/")[0][:-1]), s))
    return local + [s for s in remote if s not in set(local)]


def scene_order(out):
    """Read <out>/scenes.txt, or build it once (local subset + Hugging Face listing) and write it atomically."""
    path = osp.join(out, "scenes.txt")
    if not osp.exists(path):
        order = order_scenes(list_scenes(), HfApi().list_repo_files(REPO, repo_type="dataset"))
        os.makedirs(out, exist_ok=True)
        with open(path + ".tmp", "w") as f:
            f.write("\n".join(order) + "\n")
        os.replace(path + ".tmp", path)
    return open(path).read().split()


def write_scene(sdir, dst, stride=1):
    """Convert one raw DL3DV scene folder `sdir` to dst/NNNNN.jpg + dst/cams.json, keeping every `stride`-th frame."""
    sc = load_scene(sdir)
    os.makedirs(dst, exist_ok=True)
    for i, im in enumerate(sc["images"][::stride]):
        Image.fromarray(im.permute(1, 2, 0).numpy()).save(osp.join(dst, f"{i:05d}.jpg"), quality=95)
    json.dump({"K": sc["K"][0].tolist(), "c2w": sc["c2w"][::stride].tolist(), "stride": stride},
              open(osp.join(dst, "cams.json.tmp"), "w"))
    os.replace(osp.join(dst, "cams.json.tmp"), osp.join(dst, "cams.json"))  # cams.json = scene complete


def build_parser():
    """Command-line options of the DL3DV preparation script."""
    p = argparse.ArgumentParser(description="Prepare DL3DV scenes as 256x256 frames + OpenCV cameras for R4.")
    p.add_argument("--n", type=int, default=1000)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--nshards", type=int, default=1)
    p.add_argument("--out", default=OUT)
    p.add_argument("--stride", type=int, default=1, help="keep every k-th frame (storage); written to cams.json")
    return p


def main():
    """Convert this shard's share of the first --n scenes to 256x256 frames + cams.json (resumable)."""
    args = build_parser().parse_args()
    order = scene_order(args.out)[:args.n]
    for k, s in enumerate(order):
        dst = osp.join(args.out, s)
        if k % args.nshards != args.shard or osp.exists(osp.join(dst, "cams.json")):
            continue  # another shard's scene, or already done
        if shutil.disk_usage(args.out).free < 50e9:  # shared project disk: never fill it
            print(f"[{k}] STOP: less than 50 GB free on {args.out}", flush=True)
            break
        try:
            # Use the local copy if it exists; else download the zip into a temporary folder that is removed after
            if osp.exists(osp.join(DL3DV_ROOT, s, "transforms.json")):
                write_scene(osp.join(DL3DV_ROOT, s), dst, args.stride)
            else:
                with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR", "/tmp")) as d:
                    zp = hf_hub_download(REPO, s + ".zip", repo_type="dataset", local_dir=d)
                    with zipfile.ZipFile(zp) as z:
                        z.extractall(d)
                    write_scene(osp.join(d, osp.basename(s)), dst, args.stride)
            print(f"[{k}] {s} done", flush=True)
        except Exception as ex:  # a few scenes have broken files; skip them, the order file stays fixed
            print(f"[{k}] {s} SKIP {type(ex).__name__}: {ex}", flush=True)
    print("PREP_DONE", flush=True)


if __name__ == "__main__":
    main()
