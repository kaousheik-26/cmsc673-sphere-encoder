"""Count usable clips per candidate event class (AudioSet-strong timing rules + AudioCaps captions, CLAP rank check).

Usage (from the se2_audio_text dir): python scripts/events_stats.py [RANK]   (RANK = CLAP rank cut-off, default 20)
Prints one row per class in events_classes.EVENTS:
  strong_any  AudioSet-strong clips that contain the class at all (and have a CLAP embedding)
  strong_ok   ... that also pass the timing / no-speech / no-other-class / CLAP-rank rules (same rules as prep_data15.py)
  ac_kw       AudioCaps clips whose joined captions match exactly one candidate regex (this class)
  ac_ok       ... that also pass the CLAP-rank check
Read-only: writes nothing."""
import glob, re, sys, pandas as pd, torch
sys.path.insert(0, "scripts")
from events_classes import EVENTS, CLAP_ALSO
RANK = int(sys.argv[1]) if len(sys.argv) > 1 else 20  # a class counts if CLAP ranks it within top RANK of all labels
D = "/fs/gamma-projects/audio/audio_datasets/audioset_strong"; AC = "/fs/gamma-projects/audio/audio_datasets/audiocaps/2.0"
# CLAP text embeddings of every AudioSet label name (mids, names, emb [n_labels, D])
lab = torch.load("data/clap_all/labels.pt"); mids = lab["mids"]; names = dict(zip(mids, lab["names"]))
def load(d):
    """Load cached CLAP audio embeddings from d/audio_*.pt.
    Returns ({(dir, clip_id): row}, rank [n_clips, n_labels]) where rank[k, j] is the 1-based rank of label j
    among all labels by audio-text cosine similarity for clip k (1 = best match)."""
    ps = [torch.load(f) for f in sorted(glob.glob(f"{d}/audio_*.pt"))]
    ids = sum([p["ids"] for p in ps], []); dirs = sum([p["dir"] for p in ps], [])
    # double argsort turns similarities into ranks; +1 makes them 1-based
    emb = torch.cat([p["emb"] for p in ps]); r = (emb @ lab["emb"].T).argsort(1, descending=True).argsort(1) + 1
    return {(a, b): k for k, (a, b) in enumerate(zip(dirs, ids))}, r
sk, sr = load("data/clap_all"); ak, ar = load("data/clap_audiocaps")
# labels treated as speech / singing / music ("vox"); clips with too much of these are rejected
VOX = [m for m, n in names.items() if any(w in n.lower() for w in ["speech", "speaking", "singing", "music", "narration", "conversation", "babble", "television", "radio"])]
allm = {m: c for c, v in EVENTS.items() for m in v[0]}  # AudioSet mid -> candidate class
rows = {c: dict(strong_any=0, strong_ok=0, ac_kw=0, ac_ok=0) for c in EVENTS}
for d, tsv in [("audio_clips_train", "audioset_train_strong.tsv"), ("audio_clips", "audioset_eval_strong.tsv")]:
    df = pd.read_csv(f"{D}/{tsv}", sep="\t"); df["dur"] = df.end_time_seconds - df.start_time_seconds
    # per (clip, label): total seconds covered by its events and number of events
    g = df.groupby(["segment_id", "label"]).agg(cov=("dur", "sum"), n=("dur", "size")).reset_index()
    vox = g[g.label.isin(VOX)].groupby("segment_id")["cov"].max()  # longest speech/music label coverage per clip
    ev = g[g.label.isin(allm)].assign(c=lambda x: x.label.map(allm))
    evc = ev.groupby(["segment_id", "c"]).agg(cov=("cov", "sum"), n=("n", "sum")).reset_index()
    per = evc[evc["cov"] >= 1.0].groupby("segment_id").c.apply(set).to_dict()  # classes present >= 1 s in each clip
    for r in evc.itertuples():
        k = sk.get((d, r.segment_id))
        if k is None: continue
        rows[r.c]["strong_any"] += 1
        rk = min(int(sr[k, mids.index(m)]) for m in EVENTS[r.c][0] + CLAP_ALSO.get(r.c, []))  # best rank of any accepted label
        # event covers 0.5-8 s of the 10 s clip, <= 3 s of speech/music, no other candidate class, CLAP agrees
        if 0.5 <= r.cov <= 8.0 and vox.get(r.segment_id, 0) <= 3 and per.get(r.segment_id, {r.c}) <= {r.c} and rk <= RANK:
            rows[r.c]["strong_ok"] += 1
caps = pd.concat([pd.read_csv(f"{AC}/csvs/train.csv"), pd.read_csv(f"{AC}/csvs/test.csv")]).dropna(subset=["youtube_id", "start_time", "caption"])
caps["fid"] = caps.youtube_id + "_" + caps.start_time.astype(int).astype(str)  # AudioCaps file id = <ytid>_<start>
capl = caps.groupby("fid").caption.apply(lambda s: " ".join(s).lower()).to_dict()  # all captions of a clip joined
for (d, fid), k in ak.items():
    t = capl.get(fid)
    if not t: continue
    hit = [c for c, v in EVENTS.items() if re.search(v[1], t)]
    if len(hit) != 1: continue  # ambiguous (or no) class in the captions
    c = hit[0]; rows[c]["ac_kw"] += 1
    if min(int(ar[k, mids.index(m)]) for m in EVENTS[c][0] + CLAP_ALSO.get(c, [])) <= RANK: rows[c]["ac_ok"] += 1
t = pd.DataFrame(rows).T; t["total_ok"] = t.strong_ok + t.ac_ok
print(t.sort_values("total_ok", ascending=False).to_string())
