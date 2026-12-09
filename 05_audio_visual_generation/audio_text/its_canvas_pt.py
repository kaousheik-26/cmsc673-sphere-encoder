"""Pack the teacher's grey canvases (its_data/pairXXX/k.png, 256 x 1024) into one tensor file for SE2 fine-tuning.
train = canvases of the 84 training prompt pairs; test = the 14 held-out pairs. Writes its_canvas.pt.
its_canvas.pt = {"train": uint8 [N_train, 256, 1024], "test": uint8 [N_test, 256, 1024]}, ordered by pair id then
sample index (pair ids < len(train pairs) are train).
Input: its_data/ from its_teacher.py. Usage: python scripts/its_canvas_pt.py   (no arguments)"""
import glob, os.path as osp, sys

import numpy as np, torch
from PIL import Image

sys.path.insert(0, osp.dirname(__file__))
from its_pairs import pair_list  # noqa

ROOT = "/fs/gamma-projects/audio/kajayaku/sphere_encoder_2/se2_audio_text"
tr, te = pair_list()
out = {"train": [], "test": []}
for pid in range(len(tr) + len(te)):
    split = "train" if pid < len(tr) else "test"
    for f in sorted(glob.glob(f"{ROOT}/its_data/pair{pid:03d}/*.png")):
        out[split].append(np.asarray(Image.open(f).convert("L")))
out = {k: torch.from_numpy(np.stack(v)) for k, v in out.items()}
print({k: tuple(v.shape) for k, v in out.items()})
torch.save(out, f"{ROOT}/its_canvas.pt")
