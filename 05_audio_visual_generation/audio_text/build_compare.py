"""Media + data for the run-comparison page: page/compare/{a/*.mp3, data.json}.
Mel pictures are recomputed from each wav (same BigVGAN mel for every model) and embedded as WebP data URIs.

Sections of data.json:
  rows / summary  25-class experiments: SE2 fine-tuned with text (text5c_6k, text25c_20k) and latent DiTs on data1k
                  (latent1k = 1 epoch, latent1k_e100 = 100 epochs); generations at the settings picked in gen_at() below
  fit             latent fit on data25 (runs/latent_fit, base vs. finetuned), if present
  ev              14 event classes (data15): ev15_frozen vs. ev15_trained DiTs, latent fit (ev15_fit) and the
                  ev15_ae SE2's own sampler; only if runs/ev15_trained/eval/metrics.json exists
Also writes files.json (list of the mp3s written). No arguments; paths are fixed.
Usage: python scripts/build_compare.py   (needs the runs/*/eval outputs listed above)"""
import base64, io, json, os, sys
import numpy as np, soundfile as sf, torch
from PIL import Image

sys.path.insert(0, os.path.dirname(__file__))
from audiomel import mel_spectrogram, FRAMES, LO  # noqa

ROOT = "/fs/gamma-projects/audio/kajayaku/sphere_encoder_2/se2_audio_text"
OUT = f"{ROOT}/page/compare"
os.makedirs(f"{OUT}/a", exist_ok=True)
HI = 1.5  # upper log-mel value of the colour scale (same hi as the datasets' meta.json)
files = []  # every mp3 written, dumped to files.json at the end


def mel_pic(wav):
    """wav path -> magma mel picture (first 768 frames, LO..HI, low freq at bottom) resized to 768x120,
    as a WebP data URI. Assumes the wav is 22.05 kHz (mel_spectrogram does not resample)."""
    w, sr = sf.read(wav, dtype="float32")
    if w.ndim > 1:
        w = w.mean(1)
    m = mel_spectrogram(torch.from_numpy(w)[None])[0][:, :FRAMES]
    v = ((m - LO) / (HI - LO)).clamp(0, 1).flip(0).numpy()
    import matplotlib
    rgb = (matplotlib.colormaps["magma"](v)[..., :3] * 255).astype(np.uint8)
    im = Image.fromarray(rgb).resize((768, 120), Image.BILINEAR)
    b = io.BytesIO(); im.save(b, "WEBP", quality=82)
    return "data:image/webp;base64," + base64.b64encode(b.getvalue()).decode()


def item(wav, name):
    """Copy wav to page/compare/a/<name>.mp3 and return {"audio": relative mp3 path, "mel": data URI}."""
    w, sr = sf.read(wav)
    sf.write(f"{OUT}/a/{name}.mp3", w, sr, format="MP3")
    files.append(f"a/{name}.mp3")
    return {"audio": f"a/{name}.mp3", "mel": mel_pic(wav)}


# eval metrics of the earlier runs: ft5 / ft25 = SE2 fine-tuned with text on 5 / 25 classes (ft25s = its second eval, eval_s48),
# e1 / e100 = latent DiT trained 1 / 100 epochs on data1k
M = {k: json.load(open(f"{ROOT}/runs/{p}/metrics.json")) for k, p in
     [("ft5", "text5c_6k/eval"), ("ft25", "text25c_20k/eval"), ("ft25s", "text25c_20k/eval_s48"),
      ("e1", "latent1k/eval"), ("e100", "latent1k_e100/eval")]}
m25 = json.load(open(f"{ROOT}/data25/meta.json")); m1k = json.load(open(f"{ROOT}/data1k/meta.json"))
classes = sorted(m25["classes"])


def gen_at(r, st, cf, key="cfg"):
    """Pick the generation-grid entry of metrics r with r["generation"][i]["steps"] == st and guidance == cf
    (key "cfg" for latent-DiT runs, "cfg_deg" for SE2-sampler runs)."""
    return next(g for g in r["generation"] if g["steps"] == st and g.get(key, g.get("cfg_deg")) == cf)


ft25 = gen_at(M["ft25s"], 4, 4.0, "cfg_deg")  # SE2 sampler: 4 steps, CFG 4 deg
e1, e100 = gen_at(M["e1"], 50, 3.0), gen_at(M["e100"], 50, 3.0)  # DiT: 50 steps, CFG 3
e100b = gen_at(M["e100"], 50, 5.0)  # DiT, CFG 5
rows = []
for c in classes:
    row = {"cls": c, "name": c.replace("_", " ").capitalize(),
           "prompt": {"train": m25["classes"][c][0], "unseen": m25["unseen"][c]},
           "n25": m25["report"][c]["train"], "n1k": m1k["report"][c]["train"],
           "real": item(f"{ROOT}/runs/text25c_20k/eval/wav/recon_{c}_original.wav", f"real_{c}"),
           "acc": {"ft25": ft25["clap_acc_per_class_train_caption"][c],
                   "e1": e1["clap_acc_per_class_train_caption"][c], "e100": e100["clap_acc_per_class_train_caption"][c],
                   "e100_best": e100b["clap_acc_per_class_train_caption"][c],
                   "e100_unseen": e100["clap_acc_per_class_unseen_caption"][c]},
           "gen": {}}
    for kind in ("train", "unseen"):
        row["gen"][kind] = {
            "ft25": item(f"{ROOT}/runs/text25c_20k/eval_s48/wav/gen_{c}_{kind}_caption_0.wav", f"ft25_{c}_{kind}"),
            "e1": item(f"{ROOT}/runs/latent1k/eval/wav/gen_{c}_{kind}_caption_0.wav", f"e1_{c}_{kind}"),
            "e100": item(f"{ROOT}/runs/latent1k_e100/eval/wav/gen_{c}_{kind}_caption_0.wav", f"e100_{c}_{kind}")}
    rows.append(row)
    print(c, flush=True)

# 5-class run: one row per class with its train and unseen prompt
r5 = M["ft5"]; ft5_rows = []
for c, kind, p in r5["prompts"]:
    if kind != "train_caption":
        continue
    ft5_rows.append({"cls": c, "name": c.replace("_", " ").capitalize(),
                     "prompt": {"train": p, "unseen": next(pp for cc, kk, pp in r5["prompts"] if cc == c and kk == "unseen_caption")},
                     "real": item(f"{ROOT}/runs/text5c_6k/eval/wav/recon_{c}_original.wav", f"ft5real_{c}"),
                     "gen": {k: item(f"{ROOT}/runs/text5c_6k/eval/wav/gen_{c}_{k}_caption_0.wav", f"ft5_{c}_{k}") for k in ("train", "unseen")}})

# latent fit on data25 (released vs. fine-tuned SE2), optional
fit_data = None
FD = f"{ROOT}/runs/latent_fit"
if os.path.exists(f"{FD}/metrics.json"):
    fm = json.load(open(f"{FD}/metrics.json"))
    fit_rows = []
    for k, c in enumerate(cl["cls"] for cl in fm["clips"]):
        fit_rows.append({"cls": c, "name": c.replace("_", " ").capitalize(),
                         "true": item(f"{FD}/wav/true_{c}.wav", f"fit_true_{c}"),
                         "cells": {f"{n}_{w}": dict(item(f"{FD}/wav/{n}_{w}_{c}.wav", f"fit_{n}_{w}_{c}"),
                                                    db=fm[n][f"{w}_db"][k]) for n in ("base", "finetuned") for w in ("recon", "fit")},
                         "angle": {n: fm[n]["angle_deg"][k] for n in ("base", "finetuned")}})
    fit_data = {"rows": fit_rows, "steps": fm["steps"],
                "summary": {n: {q: fm[n][q] for q in ("recon_db_mean", "fit_db_mean", "angle_deg_mean", "curve")} for n in ("base", "finetuned")}}
    print("latent fit rows", len(fit_rows), flush=True)

curve = [json.loads(l) for l in open(f"{ROOT}/runs/latent1k_e100/log.jsonl")]  # training log: loss and CLAP accuracy
summary = {
    "ft5": {"recon": r5["recon"]["finetuned"]["mel_err_db"], "released": r5["recon"]["released"]["mel_err_db"],
            "grid": [(g["steps"], g["cfg_deg"], g["clap_acc_train_caption"], g["clap_acc_unseen_caption"]) for g in r5["generation"]],
            "real": r5["clap_acc_reference"]["real_test_audio"]},
    "ft25": {"recon": M["ft25"]["recon"]["finetuned"]["mel_err_db"], "released": M["ft25"]["recon"]["released"]["mel_err_db"],
             # grid tuples: (steps, guidance, CLAP acc train prompt, CLAP acc unseen prompt, diversity dB, NN-to-train dB);
             # the 4-step / CFG 4 entry is taken from eval_s48 instead of eval
             "grid": [(g["steps"], g["cfg_deg"], g["clap_acc_train_caption"], g["clap_acc_unseen_caption"], g["within_prompt_diversity_db"], g["nn_train_db_mean"])
                      for g in M["ft25"]["generation"] + M["ft25s"]["generation"] if not (g["steps"] == 4 and g["cfg_deg"] == 4.0 and g in M["ft25"]["generation"])],
             "real": M["ft25"]["clap_acc_reference"]["real_test_audio"], "nn_real": M["ft25"]["nn_train_db_real_test"]},
    "e1": {"grid": [(g["steps"], g["cfg"], g["clap_acc_train_caption"], g["clap_acc_unseen_caption"], g["within_prompt_diversity_db"], g["nn_train_db_mean"]) for g in M["e1"]["generation"]]},
    "e100": {"recon": M["e100"]["recon_frozen_se2"]["mel_err_db"],
             "grid": [(g["steps"], g["cfg"], g["clap_acc_train_caption"], g["clap_acc_unseen_caption"], g["within_prompt_diversity_db"], g["nn_train_db_mean"]) for g in M["e100"]["generation"]],
             "real": M["e100"]["clap_acc_reference"]["real_test_audio"], "nn_real": M["e100"]["nn_train_db_real_test"],
             "curve": [{"step": l["step"], "train": l["clap_acc_train"], "unseen": l["clap_acc_unseen"]} for l in curve if "clap_acc_train" in l],
             "loss": [{"step": l["step"], "loss": l["loss"]} for l in curve if "loss" in l]},
    "n_train": {"ft5": 100, "ft25": sum(c["split"] == "train" for c in m25["clips"]), "e": sum(c["split"] == "train" for c in m1k["clips"])},
}

# ---------------- 14 event classes: exp 1 (frozen SE2) vs exp 2 (SE2 trained on these classes) ----------------
ev = None
if os.path.exists(f"{ROOT}/runs/ev15_trained/eval/metrics.json"):
    m15 = json.load(open(f"{ROOT}/data15/meta.json"))
    E = {k: json.load(open(f"{ROOT}/runs/{k}/eval/metrics.json")) for k in ("ev15_frozen", "ev15_trained")}
    g15 = {k: gen_at(E[k], 50, 3.0) for k in E}
    cls15 = sorted(m15["classes"])
    first = {}  # first test clip id of each class = the "real" example on the page
    for c in m15["clips"]:
        if c["split"] == "test" and c["cls"] not in first:
            first[c["cls"]] = c["id"]
    erows = []
    for c in cls15:
        r = {"cls": c, "name": c.replace("_", " ").capitalize(), "n": m15["report"][c]["train"],
             "prompt": {"train": m15["classes"][c][0], "unseen": m15["unseen"][c]},
             "real": item(f"{ROOT}/data15/wav/{first[c]}.wav", f"ev_real_{c}"),
             "acc": {k: {kind: g15[k][f"clap_acc_per_class_{kind}_caption"][c] for kind in ("train", "unseen")} for k in E},
             "gen": {kind: {k: item(f"{ROOT}/runs/{k}/eval/wav/gen_{c}_{kind}_caption_0.wav", f"{k}_{c}_{kind}") for k in E}
                     for kind in ("train", "unseen")}}
        erows.append(r); print("ev", c, flush=True)
    fm = json.load(open(f"{ROOT}/runs/ev15_fit/metrics.json"))
    models = [n for n in ("base", "frozen", "trained") if n in fm]
    frows = []
    for k, t in enumerate(fm["tags"]):
        if not t.endswith("_0"):  # show only the first of the 2 fitted clips per class
            continue
        c = t[:-2]
        frows.append({"cls": c, "name": c.replace("_", " ").capitalize(),
                      "true": item(f"{ROOT}/runs/ev15_fit/wav/true_{t}.wav", f"evfit_true_{c}"),
                      "cells": {f"{n}_{w}": dict(item(f"{ROOT}/runs/ev15_fit/wav/{n}_{w}_{t}.wav", f"evfit_{n}_{w}_{c}"), db=fm[n][f"{w}_db"][k])
                                for n in models for w in ("recon", "fit")}})
    ae = None  # ev15_ae SE2's own text-to-sound sampler, if evaluated
    if os.path.exists(f"{ROOT}/runs/ev15_ae/eval/metrics.json"):
        ra = json.load(open(f"{ROOT}/runs/ev15_ae/eval/metrics.json"))
        ae = {"recon": ra["recon"], "grid": [(g["steps"], g["cfg_deg"], g["clap_acc_train_caption"], g["clap_acc_unseen_caption"],
                                                g["within_prompt_diversity_db"], g["nn_train_db_mean"]) for g in ra["generation"]]}
    ev = {"rows": erows, "fit": {"rows": frows, "n_clips": len(fm["tags"]), "steps": fm["steps"],
                                  "summary": {n: {q: fm[n][q] for q in ("recon_db_mean", "fit_db_mean", "angle_deg_mean", "curve")} for n in models}},
          "grid": {k: [(g["steps"], g["cfg"], g["clap_acc_train_caption"], g["clap_acc_unseen_caption"], g["within_prompt_diversity_db"], g["nn_train_db_mean"])
                       for g in E[k]["generation"]] for k in E},
          "ref": E["ev15_frozen"]["clap_acc_reference"], "nn_real": E["ev15_frozen"]["nn_train_db_real_test"],
          "recon": {k: E[k]["recon_frozen_se2"]["mel_err_db"] for k in E},
          "curve": {k: [{"step": l["step"], "train": l["clap_acc_train"], "unseen": l["clap_acc_unseen"]}
                        for l in map(json.loads, open(f"{ROOT}/runs/{k}/log.jsonl")) if "clap_acc_train" in l] for k in E},
          "ae": ae, "n_train": sum(c["split"] == "train" for c in m15["clips"])}
json.dump({"ev": ev, "rows": rows, "ft5": ft5_rows, "summary": summary, "fit": fit_data}, open(f"{OUT}/data.json", "w"))
json.dump(files, open(f"{OUT}/files.json", "w"))
print(len(files), "audio files; data.json %.1f MB" % (os.path.getsize(f"{OUT}/data.json") / 1e6))
