"""First-frame jump statistic for the Animal Kingdom SE2 cache -> <dir>/jumpstats.json.

Per video, consecutive-frame angles (deg, whole 256x384 latent) over the first --span stored frames. "typical" =
median step over steps 1..span-2 (excluding step 0->1). Reports how often step 0->1 is > 2x / > 3x typical
(a transition / cross-fade at the very start), and the same for step offset->offset+1 (the first step of window 0
once --offset frames are skipped) as a control.

  python 04_video_generation/scripts/ak_jumpstats.py [--dir .../se2_base256_fps8] [--offset 4] [--span 37]
"""
import argparse
import glob
import json
import os.path as osp

import numpy as np
import torch

from halfsphere.geometry import angle_deg

p = argparse.ArgumentParser()
p.add_argument("--dir", default="/fs/gamma-projects/audio/aryanvib/datasets/animal_kingdom/se2_base256_fps8")
p.add_argument("--offset", type=int, default=4)
p.add_argument("--span", type=int, default=37, help="frames read per video (window 0 after the offset ends at 36)")
args = p.parse_args()


def main():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    per = {}
    for f in sorted(glob.glob(osp.join(args.dir, "rank*", "index.json"))):
        idx = json.load(open(f))
        mm = np.memmap(osp.join(osp.dirname(f), "latents.f16"), dtype=np.float16, mode="r",
                       shape=(idx["n_frames"], *idx["latent_shape"]))
        for v in idx["videos"]:
            n = min(v["n_frames"], args.span)
            if n < args.offset + 3:
                continue
            z = torch.from_numpy(np.array(mm[v["start"]:v["start"] + n])).to(dev).float()
            a = angle_deg(z[:-1], z[1:]).cpu().numpy()
            typ = float(np.median(a[1:]))
            per[v["video_id"]] = {"step01": float(a[0]), "step_off": float(a[args.offset]), "typical": typ,
                                  "ratio01": float(a[0] / max(typ, 1e-6)),
                                  "ratio_off": float(a[args.offset] / max(typ, 1e-6))}
    r01 = np.array([x["ratio01"] for x in per.values()])
    roff = np.array([x["ratio_off"] for x in per.values()])
    summ = {"n_videos": len(per), "span_frames": args.span, "offset": args.offset,
            "typical_step_deg_median": float(np.median([x["typical"] for x in per.values()])),
            "step01_deg_median": float(np.median([x["step01"] for x in per.values()])),
            "frac_step01_gt2x": float((r01 > 2).mean()), "frac_step01_gt3x": float((r01 > 3).mean()),
            "n_step01_gt2x": int((r01 > 2).sum()), "n_step01_gt3x": int((r01 > 3).sum()),
            f"frac_step{args.offset}{args.offset + 1}_gt2x": float((roff > 2).mean()),
            f"frac_step{args.offset}{args.offset + 1}_gt3x": float((roff > 3).mean())}
    json.dump({"summary": summ, "videos": per}, open(osp.join(args.dir, "jumpstats.json"), "w"))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
