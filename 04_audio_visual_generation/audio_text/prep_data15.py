"""Event-class dataset: recurring, separated sound events (mostly animal calls), as many clips as are available (cap --max).
The classes are events_classes.CHOSEN (14 entries; the run / output names say "15").

A clip qualifies for class C when
  AudioSet-strong: C's events cover 0.5-8 s of the 10 s (so the sound is not on throughout), no speech/singing/music
      over 3 s, no other chosen class for >= 1 s, and CLAP ranks C (its call or the animal) within its top --rank of
      all 456 AudioSet labels;
  AudioCaps: the human captions name exactly one chosen class, the same CLAP check, and the audio is not
      loud throughout (share of frames within 6 dB of the clip's 95th-percentile loudness must not exceed the 90th
      percentile of that share over the class's AudioSet-strong clips, which are timed by hand).
Test: 10 AudioSet-strong clips per class. A YouTube video is used once. Writes <out>/meta.json, mels.pt, text_emb.pt,
wav/ (test clips, 22.05 kHz).

Outputs:
  mels.pt      float16 [N, 80, 861] natural-log mel (BigVGAN settings, audiomel.py), padded with LO; 861 frames = 10 s
  text_emb.pt  {"texts": [...], "emb": [n_texts, 512] L2-normalised CLAP text embeddings} for the class prompts,
               the unseen prompts and the AudioCaps human captions
  meta.json    hi/lo image scale, class prompts, per-class report, and one record per clip (same order as mels.pt)
Must be run from the se2_audio_text dir (relative data/clap_* paths).
Usage: python scripts/prep_data15.py --out data15 [--n_test 10 --max 1500 --rank 20 --workers 12]"""
import argparse, glob, json, os, os.path as osp, random, re, sys
from multiprocessing import Pool

import numpy as np, pandas as pd, soundfile as sf, torch
from scipy.signal import resample_poly

sys.path.insert(0, osp.dirname(__file__))
from audiomel import SR, mel_spectrogram, LO  # noqa
from events_classes import EVENTS, CLAP_ALSO, CHOSEN  # noqa

D = "/fs/gamma-projects/audio/audio_datasets/audioset_strong"
AC = "/fs/gamma-projects/audio/audio_datasets/audiocaps/2.0"
NFR = 861  # mel frames stored per clip: 10 s * 22050 / 256 hop = 861


def load_clap(d, lab):
    """Load cached CLAP audio embeddings from d/audio_*.pt and rank every AudioSet label for every clip.
    Returns ({(dir, clip_id): row}, rank [n_clips, n_labels]); rank is 1-based (1 = most similar label)."""
    ps = [torch.load(f) for f in sorted(glob.glob(f"{d}/audio_*.pt"))]
    ids = sum([p["ids"] for p in ps], []); dirs = sum([p["dir"] for p in ps], [])
    emb = torch.cat([p["emb"] for p in ps])
    return {(a, b): k for k, (a, b) in enumerate(zip(dirs, ids))}, (emb @ lab["emb"].T).argsort(1, descending=True).argsort(1) + 1


def work(job):
    """Worker: read one wav and compute its mel and loudness statistic.
    job = (path, keep_wave). Returns None for unreadable, shorter than 9 s, or near-silent (RMS < 1e-3) clips, else
    (mel float16 [80, NFR] padded with LO, n valid frames, busy, wave at 22.05 kHz if keep_wave else None).
    busy = share of frames whose energy is within 6 dB of the clip's 95th-percentile frame energy
    (high = loud throughout, i.e. a continuous sound rather than separated events)."""
    path, keep = job
    torch.set_num_threads(1)  # many pool workers; avoid thread oversubscription
    try:
        w, sr = sf.read(path, dtype="float32", always_2d=True)
    except Exception:
        return None
    w = w.mean(1)  # to mono
    if len(w) < 9.0 * sr or np.sqrt((w ** 2).mean()) < 1e-3:
        return None
    w = w[:10 * sr]  # first 10 s
    if sr != SR:
        w = resample_poly(w, SR, sr).astype(np.float32)
    w = np.clip(w / max(1.0, np.abs(w).max()), -1, 1)  # only scale down if it clips; never amplify
    m = mel_spectrogram(torch.from_numpy(w)[None])[0]  # [80, frames], natural log of mel magnitude
    nfr = min(NFR, m.shape[-1])
    # loudness envelope: frame energy in dB; share of frames within 6 dB of the 95th percentile
    e = 10 * torch.log10(torch.exp(2 * m[:, :nfr]).mean(0) + 1e-10)  # exp(2*log|X|) = power; mean over bands -> dB
    busy = float((e >= torch.quantile(e, 0.95) - 6).float().mean())
    if m.shape[-1] < NFR:  # pad short clips with the log-mel floor (silence)
        m = torch.cat([m, torch.full((m.shape[0], NFR - m.shape[-1]), LO)], -1)
    return m[:, :NFR].half().numpy(), nfr, busy, (w if keep else None)


def main():
    """Select clips (AudioSet-strong + AudioCaps), compute mels in a process pool, filter continuous AudioCaps clips,
    split train/test, embed all prompts/captions with CLAP and write the dataset files."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_test", type=int, default=10)
    ap.add_argument("--max", type=int, default=1500, help="cap on train clips per class")
    ap.add_argument("--rank", type=int, default=20)
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    os.makedirs(osp.join(a.out, "wav"), exist_ok=True)
    lab = torch.load("data/clap_all/labels.pt"); mids = lab["mids"]; names = dict(zip(mids, lab["names"]))
    sk, sr_ = load_clap("data/clap_all", lab); ak, ar = load_clap("data/clap_audiocaps", lab)
    VOX = [m for m, n in names.items() if any(w in n.lower() for w in ["speech", "speaking", "singing", "music", "narration", "conversation", "babble", "television", "radio"])]
    allm = {m: c for c in CHOSEN for m in EVENTS[c][0]}  # AudioSet mid -> chosen class
    # best (lowest) CLAP rank over the class's own mids and its CLAP_ALSO mids, for clip row k of rank table R
    crank = lambda R, k, c: min(int(R[k, mids.index(m)]) for m in EVENTS[c][0] + CLAP_ALSO.get(c, []))  # noqa

    # --- AudioSet-strong candidates (hand-timed events) ---
    strong = {c: [] for c in CHOSEN}
    for d, tsv in [("audio_clips_train", "audioset_train_strong.tsv"), ("audio_clips", "audioset_eval_strong.tsv")]:
        df = pd.read_csv(f"{D}/{tsv}", sep="\t"); df["dur"] = df.end_time_seconds - df.start_time_seconds
        # per (clip, label): seconds covered and number of events
        g = df.groupby(["segment_id", "label"]).agg(cov=("dur", "sum"), n=("dur", "size")).reset_index()
        vox = g[g.label.isin(VOX)].groupby("segment_id")["cov"].max()  # longest speech/music coverage per clip
        # per (clip, chosen class): summed coverage / event count over the class's mids
        evc = g[g.label.isin(allm)].assign(c=lambda x: x.label.map(allm)).groupby(["segment_id", "c"]).agg(cov=("cov", "sum"), n=("n", "sum")).reset_index()
        per = evc[evc["cov"] >= 1.0].groupby("segment_id").c.apply(set).to_dict()  # chosen classes present >= 1 s
        labs = df.groupby("segment_id").label.apply(lambda s: sorted(set(s))).to_dict()
        for r in evc.itertuples():
            k = sk.get((d, r.segment_id))
            # need a CLAP embedding, 0.5-8 s coverage, <= 3 s speech/music, and no other chosen class
            if k is None or not (0.5 <= r.cov <= 8.0) or vox.get(r.segment_id, 0) > 3 or not per.get(r.segment_id, {r.c}) <= {r.c}:
                continue
            rk = crank(sr_, k, r.c)
            if rk <= a.rank:
                strong[r.c].append(dict(id=r.segment_id, dir=d, src="strong", cov_s=round(float(r.cov), 2), n_events=int(r.n),
                                        clap_rank=rk, labels=labs[r.segment_id], path=f"{D}/{d}/{r.segment_id}.wav"))
    # --- AudioCaps candidates (caption keyword match) ---
    caps = pd.concat([pd.read_csv(f"{AC}/csvs/train.csv"), pd.read_csv(f"{AC}/csvs/test.csv")]).dropna(subset=["youtube_id", "start_time", "caption"])
    caps["fid"] = caps.youtube_id + "_" + caps.start_time.astype(int).astype(str)
    capl = caps.groupby("fid").caption.apply(list).to_dict()
    acd = {c: [] for c in CHOSEN}
    for (d, fid), k in ak.items():
        if fid not in capl:
            continue
        t = " ".join(capl[fid]).lower()
        hit = [c for c in EVENTS if re.search(EVENTS[c][1], t)]  # all 21 candidates count as conflicts
        if len(hit) != 1 or hit[0] not in CHOSEN:
            continue
        rk = crank(ar, k, hit[0])
        if rk <= a.rank:
            acd[hit[0]].append(dict(id=fid, dir="audiocaps", src="audiocaps", clap_rank=rk, hcaps=capl[fid],
                                    path=f"{AC}/audios/audiocaps_raw_audio/{fid}.wav"))

    # shuffle (seed 0) and keep at most one clip per YouTube video across all classes and both sources;
    # strong clips are queued before AudioCaps clips within each class
    rng = random.Random(0); yt = lambda s: s.rsplit("_", 1)[0]  # noqa
    used, queue = set(), []
    for c in CHOSEN:
        for lst in (strong[c], acd[c]):
            rng.shuffle(lst)
            for x in lst:
                if yt(x["id"]) in used:
                    continue
                used.add(yt(x["id"])); x["cls"] = c; queue.append(x)
    print("queued", len(queue), flush=True)
    with Pool(a.workers) as P:
        out = P.map(work, [(x["path"], x["src"] == "strong") for x in queue], chunksize=8)  # keep waves of strong clips (test candidates)

    # loudness-envelope threshold per class from the hand-timed strong clips
    thr, report, clips, mels = {}, {}, [], []
    for c in CHOSEN:
        b = [o[2] for x, o in zip(queue, out) if o is not None and x["cls"] == c and x["src"] == "strong"]
        thr[c] = float(np.quantile(b, 0.9)) if len(b) >= 5 else 0.5  # fallback 0.5 when too few strong clips
    ntest = {c: 0 for c in CHOSEN}; ntr = {c: 0 for c in CHOSEN}; nac = {c: 0 for c in CHOSEN}; nbusy = {c: 0 for c in CHOSEN}
    for x, o in zip(queue, out):
        if o is None:
            continue
        c = x["cls"]; m, nfr, busy, w = o
        if x["src"] == "audiocaps" and busy > thr[c]:  # AudioCaps clip too continuous -> drop
            nbusy[c] += 1; continue
        if x["src"] == "strong" and ntest[c] < a.n_test:  # first n_test strong clips per class become the test set
            split = "test"; ntest[c] += 1
            sf.write(osp.join(a.out, "wav", f"{x['id']}.wav"), w, SR, subtype="PCM_16")
        else:
            if ntr[c] >= a.max:
                continue
            split = "train"; ntr[c] += 1; nac[c] += x["src"] == "audiocaps"
        x = dict(x); x.pop("path"); x.update(split=split, nfr=nfr, busy=round(busy, 3), captions=EVENTS[c][2])
        clips.append(x); mels.append(torch.from_numpy(m))
    for c in CHOSEN:
        report[c] = dict(strong_ok=len(strong[c]), audiocaps_ok=len(acd[c]), audiocaps_dropped_continuous=nbusy[c],
                         busy_threshold=round(thr[c], 3), test=ntest[c], train=ntr[c], train_from_audiocaps=nac[c])
        print(f"{c:14s} {report[c]}", flush=True)
    mels = torch.stack(mels)  # [N, 80, NFR] float16
    torch.save(mels, osp.join(a.out, "mels.pt"))
    # --- CLAP text embeddings for every prompt / caption the training and evaluation may use ---
    from transformers import ClapModel, ClapProcessor
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    clap = ClapModel.from_pretrained("laion/clap-htsat-unfused").to(dev).eval()
    proc = ClapProcessor.from_pretrained("laion/clap-htsat-unfused")
    texts = sorted({t for c in CHOSEN for t in EVENTS[c][2]} | {EVENTS[c][3] for c in CHOSEN} | {h for x in clips for h in x.get("hcaps", [])})
    embs = []
    with torch.no_grad():
        for i in range(0, len(texts), 256):
            t = proc(text=texts[i:i + 256], return_tensors="pt", padding=True).to(dev)
            e = clap.get_text_features(**t); e = getattr(e, "pooler_output", e)  # newer transformers return an output object
            embs.append(torch.nn.functional.normalize(e.float(), dim=-1).cpu())
    torch.save({"texts": texts, "emb": torch.cat(embs)}, osp.join(a.out, "text_emb.pt"))
    # hi = upper log-mel value of the image scale (audiomel.to_img), lo = BigVGAN floor log(1e-5)
    json.dump(dict(hi=1.5, lo=LO, classes={c: EVENTS[c][2] for c in CHOSEN}, unseen={c: EVENTS[c][3] for c in CHOSEN},
                   report=report, clips=clips), open(osp.join(a.out, "meta.json"), "w"), indent=0)
    print("PREP_DONE", len(clips), "mels", tuple(mels.shape), "texts", len(texts), flush=True)


if __name__ == "__main__":
    main()
