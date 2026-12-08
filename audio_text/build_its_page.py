"""Media + data for the images-that-sound comparison page: page/its/{m/*.webp, m/*.mp3, data.json}.
Teacher = Images that Sound re-implementation (its_data); distilled = runs/its_distill/eval (CFG 3); zero-shot = runs/its_zeroshot.
Per class and split (train = seen pair, test = held-out pair): the teacher sample with the best CLIP + CLAP rank and the
first sample its_distill.py saved. Zero-shot rows only for audio weights 0, 0.5 and 1. No arguments; paths are fixed.
Inputs: its_data/scores_*.jsonl, runs/its_distill/eval/metrics.json, runs/its_zeroshot/metrics.json.
Usage: python scripts/build_its_page.py"""
import json, glob, os, os.path as osp, sys
import numpy as np, soundfile as sf
from PIL import Image

ROOT = "/fs/gamma-projects/audio/kajayaku/sphere_encoder_2/se2_audio_text"
OUT = f"{ROOT}/page/its"
os.makedirs(f"{OUT}/m", exist_ok=True)
sys.path.insert(0, osp.dirname(__file__))
from its_pairs import PAIRS  # noqa


def media(png, wav, name, crop=True):
    """Save the canvas png as m/<name>.webp (grey; 1024-wide canvases cropped to 992 px if crop) and the wav as
    m/<name>.mp3. Returns the relative paths {"img", "audio"}."""
    im = Image.open(png).convert("L")
    if crop and im.size[0] == 1024:
        im = im.crop((0, 0, 992, 256))          # drop the black band, as in the paper's image view
    im.save(f"{OUT}/m/{name}.webp", "WEBP", quality=85)
    w, sr = sf.read(wav)
    sf.write(f"{OUT}/m/{name}.mp3", w, sr, format="MP3")
    return {"img": f"m/{name}.webp", "audio": f"m/{name}.mp3"}


def rank_best(rows):
    """Teacher score row with the smallest CLIP rank + CLAP rank (0 = best)."""
    c = np.argsort(np.argsort([-r["clip"] for r in rows])); s = np.argsort(np.argsort([-r["clap"] for r in rows]))
    return rows[int(np.argmin(c + s))]


trows = [json.loads(l) for f in sorted(glob.glob(f"{ROOT}/its_data/scores_*.jsonl")) for l in open(f)]  # all teacher samples
D = json.load(open(f"{ROOT}/runs/its_distill/eval/metrics.json"))  # its_distill.py eval output
data = {"classes": [], "summary": {}, "zeroshot": {}}

# summary scores
for sp in ["train", "test"]:
    ps = [p for p in D["pairs"] if p["split"] == sp]
    data["summary"][sp] = {
        "teacher": {k: float(np.mean([p["teacher"][k] for p in ps])) for k in ["clip", "clap"]},
        "distilled": {cfg: {k: float(np.mean([p["distilled"][cfg][k] for p in ps])) for k in ["clip", "clap"]} for cfg in ["1.0", "3.0", "5.0"]},
        "sec": {cfg: float(np.mean([p["distilled"][cfg]["sec_per_sample"] for p in ps])) for cfg in ["1.0", "3.0", "5.0"]},
    }
# mean teacher scores over all its samples, per split
data["summary"]["teacher_all"] = {sp: {k: float(np.mean([r[k] for r in trows if r["split"] == sp])) for k in ["clip", "clap"]} | {"n": sum(r["split"] == sp for r in trows)} for sp in ["train", "test"]}

for c in PAIRS:
    entry = {"cls": c, "pairs": []}
    for sp in ["train", "test"]:
        p = next(p for p in D["pairs"] if p["cls"] == c and p["split"] == sp)
        tt = [r for r in trows if r["image_prompt"] == p["image_prompt"] and r["audio_prompt"] == p["audio_prompt"]]
        b = rank_best(tt)
        t = media(f"{ROOT}/its_data/pair{b['pair']:03d}/{b['k']:03d}.png", f"{ROOT}/its_data/pair{b['pair']:03d}/{b['k']:03d}.wav", f"t_{sp}_{c}")
        j = p["distilled"]["saved"][0]  # first saved distilled sample (saved at its_distill's main_cfg)
        d = media(f"{ROOT}/runs/its_distill/eval/img/{sp}_{c}_{j}.png", f"{ROOT}/runs/its_distill/eval/wav/{sp}_{c}_{j}.wav", f"d_{sp}_{c}")
        dd = p["distilled"]["3.0"]
        entry["pairs"].append(dict(split=sp, image_prompt=p["image_prompt"], audio_prompt=p["audio_prompt"],
                                   teacher=dict(t, clip=b["clip"], clap=b["clap"], mean_clip=p["teacher"]["clip"], mean_clap=p["teacher"]["clap"], n=len(tt)),
                                   distilled=dict(d, clip=dd["clip_each"][j], clap=dd["clap_each"][j], mean_clip=dd["clip"], mean_clap=dd["clap"])))
    data["classes"].append(entry)
    print("class", c, flush=True)

Z = json.load(open(f"{ROOT}/runs/its_zeroshot/metrics.json"))
data["zeroshot"]["angles"] = Z["angles"]
data["zeroshot"]["weights"] = sorted({r["w"] for r in Z["rows"]})
data["zeroshot"]["summary"] = {str(w): {k: float(np.mean([r[k] for r in Z["rows"] if r["w"] == w])) for k in ["clip", "clap", "clap_acc"]} for w in data["zeroshot"]["weights"]}
data["zeroshot"]["rows"] = []
for r in Z["rows"]:
    if r["w"] not in (0.0, 0.5, 1.0):
        continue
    j = r["saved"][0]; tag = f"w{r['w']:g}_{r['cls']}_{j}"
    m = media(f"{ROOT}/runs/its_zeroshot/img/canvas_{tag}.png", f"{ROOT}/runs/its_zeroshot/wav/{tag}.wav", f"z_{r['w']:g}_{r['cls']}", crop=False)
    m["mel"] = f"m/zm_{r['w']:g}_{r['cls']}.webp"  # also the colour mel picture of the zero-shot sample
    Image.open(f"{ROOT}/runs/its_zeroshot/img/mel_{tag}.png").convert("RGB").save(f"{OUT}/{m['mel']}", "WEBP", quality=85)
    data["zeroshot"]["rows"].append(dict(w=r["w"], cls=r["cls"], imagenet=r["imagenet_name"], sound=r["sound_prompt"],
                                         clip=r["clip_each"][j], clap=r["clap_each"][j], **m))
json.dump(data, open(f"{OUT}/data.json", "w"))
print("files", len(os.listdir(f"{OUT}/m")))
