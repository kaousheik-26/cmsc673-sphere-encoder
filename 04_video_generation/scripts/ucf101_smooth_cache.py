"""Control target set: temporally smoothed ENCODER latents (spherified Gaussian average, sigma frames), no search.
Same layout as the encoder cache.  python 04_video_generation/scripts/ucf101_smooth_cache.py --sigma 1.5 --out workspace/ucf101_cache/smooth_enc"""
import argparse, json, os, os.path as osp
import numpy as np, torch
from spherevideo.ucf101 import load_class_cache
import importlib.util, sys
p = argparse.ArgumentParser()
p.add_argument("--enc_cache", default="workspace/ucf101_cache/fps8_imagenet256")
p.add_argument("--out", required=True)
p.add_argument("--cls", default="HorseRiding")
p.add_argument("--sigma", type=float, default=1.5)
a = p.parse_args()
sys.argv = [sys.argv[0], "--out", a.out]
spec = importlib.util.spec_from_file_location("srch", osp.join(osp.dirname(osp.abspath(__file__)), "ucf101_search.py")); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
mm, idx = load_class_cache(a.enc_cache, a.cls)
Z = torch.from_numpy(np.array(mm, dtype=np.float16)).cuda()
d = osp.join(a.out, a.cls); os.makedirs(d, exist_ok=True)
arr = np.memmap(osp.join(d, "latents.f16"), dtype=np.float16, mode="w+", shape=mm.shape)
for c in idx["clips"]:
    for st in c["starts"]:
        arr[st:st + c["length"]] = m.smooth_path(Z[st:st + c["length"]], a.sigma).half().cpu().numpy()
arr.flush()
json.dump(dict(idx) | {"smooth_enc": {"sigma": a.sigma}}, open(osp.join(d, "index.json"), "w"))
print("ok", mm.shape)
