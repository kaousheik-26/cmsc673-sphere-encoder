"""Unit tests for the dataset-preparation modules: events_classes.py (class table + AudioCaps caption regexes),
events_stats.py (its load() helper only: the module runs its whole report at import), prep_data.py,
prep_data_classes.py, prep_data25.py (class tables), prep_data15.py and prep_data1k.py (wav -> mel workers,
CLAP-rank loaders, caption keyword rules). Tiny wavs / CLAP shards are written to tmp_path; the real AudioSet /
AudioCaps dirs, CLAP and the main() selection pipelines are not used.

Usage: python -m pytest tests/test_data_prep.py -q   (from audio_text/)
"""
import re

import numpy as np
import pytest
import soundfile as sf
import torch

import events_classes as EC
import prep_data
import prep_data1k
import prep_data15
import prep_data25
import prep_data_classes
from _srcfunc import load_func
from audiomel import LO, SR


def hits(text):
    """Candidate classes whose AudioCaps regex matches the lower-cased caption (as in prep_data15 / events_stats)."""
    return [c for c, v in EC.EVENTS.items() if re.search(v[1], text.lower())]


def kw_hits(text):
    """prep_data1k caption rule: KW matches, then SUB overlaps resolved (same two lines as prep_data1k.main)."""
    h = {c for c, p in prep_data1k.KW.items() if re.search(p, text.lower())}
    return {c for c in h if not any((o, c) in prep_data1k.SUB for o in h)}


# ---------------------------------------------------------------- events_classes
def test_events_sizes():
    """21 candidate classes, 14 chosen, chosen are unique and a subset of the candidates."""
    assert len(EC.EVENTS) == 21 and len(EC.CHOSEN) == 14
    assert len(set(EC.CHOSEN)) == 14 and set(EC.CHOSEN) <= set(EC.EVENTS)


@pytest.mark.parametrize("cls", list(EC.EVENTS))
def test_event_tuple_structure(cls):
    """Each entry: non-empty AudioSet mid list, compilable regex, 3 distinct training captions, 1 unseen caption."""
    mids, rx, caps, unseen = EC.EVENTS[cls]
    assert mids and all(re.fullmatch(r"/[mt]/\w+", m) for m in mids)
    re.compile(rx)
    assert len(caps) == 3 == len(set(caps)) and isinstance(unseen, str) and unseen not in caps


def test_clap_also_keys_are_candidates():
    """CLAP_ALSO only adds labels for known candidate classes."""
    assert set(EC.CLAP_ALSO) <= set(EC.EVENTS)


@pytest.mark.parametrize("cls", EC.CHOSEN)
def test_first_training_caption_matches_only_own_regex(cls):
    """The first training prompt of every chosen class is recognised as exactly that class."""
    assert hits(EC.EVENTS[cls][2][0]) == [cls]


@pytest.mark.parametrize("text,cls", [("A dog barks loudly", "dog_bark"), ("a cat meows twice", "cat_meow"),
                                      ("birds chirp in the trees", "bird_chirp"), ("a rooster crows loudly", "rooster_crow"),
                                      ("church bells ring", "church_bell"), ("gunfire in the distance", "gunshot"),
                                      ("a man coughs", "cough"), ("a frog ribbits", "frog_croak"),
                                      ("ducks quack on a pond", "duck_quack"), ("a sheep baas", "sheep_bleat")])
def test_caption_regex_matches(text, cls):
    """Typical AudioCaps captions are assigned to the right single class (case-insensitive via lower())."""
    assert hits(text) == [cls]


@pytest.mark.parametrize("text", ["a car engine revs", "a man speaks", "the bark of an old tree", "wind blowing", ""])
def test_caption_regex_rejects(text):
    """Captions without any event keyword match no class."""
    assert hits(text) == []


def test_caption_conflict_two_classes():
    """A caption naming two classes hits both (prep_data15 drops such clips: len(hit) != 1)."""
    assert set(hits("a dog barks while a cat meows")) == {"dog_bark", "cat_meow"}


def test_neighbour_is_not_a_horse():
    """'neighbour'/'neighbor' must not trigger horse_neigh (regression: r'\\bneigh' used to match)."""
    assert hits("a neighbour knocks on the door") == ["knock"]
    assert hits("a neighbor knocks on the door") == ["knock"]
    assert hits("the horse neighs") == ["horse_neigh"]


def test_whinnies_matches_horse():
    """'a horse whinnies' should be horse_neigh."""
    assert hits("a horse whinnies") == ["horse_neigh"]
    assert hits("a pony whinnied") == ["horse_neigh"]
    assert hits("horses whinnying") == ["horse_neigh"]


# ---------------------------------------------------------------- prep_data / prep_data_classes / prep_data25
def test_prep_data_tables():
    """prep_data: 5 classes, UNSEEN for each, 3 distinct captions, unseen caption not among them."""
    assert len(prep_data.CLASSES) == 5 and set(prep_data.UNSEEN) == set(prep_data.CLASSES)
    for c, (_, caps) in prep_data.CLASSES.items():
        assert len(set(caps)) == 3 and prep_data.UNSEEN[c] not in caps


def test_prep_data_classes_mid_matches_prep_data():
    """prep_data_classes.MID (used by verify_labels) agrees with prep_data.CLASSES."""
    assert prep_data_classes.MID == {c: v[0] for c, v in prep_data.CLASSES.items()}


def test_prep_data25_tables():
    """prep_data25: 25 classes, mids unique across classes, 3 captions + 1 unseen caption each; prep_data1k reuses it."""
    C = prep_data25.CLASSES
    assert len(C) == 25
    all_mids = [m for ms, _, _ in C.values() for m in ms]
    assert len(all_mids) == len(set(all_mids))
    for ms, caps, unseen in C.values():
        assert ms and len(set(caps)) == 3 and unseen not in caps
    assert prep_data1k.CLASSES is C


@pytest.mark.parametrize("cls", ["church_bell", "chainsaw", "helicopter", "rain"])
def test_prep_data25_keeps_first_dataset_mids(cls):
    """Classes shared with the 5-class set keep the same AudioSet mid."""
    assert prep_data.CLASSES[cls][0] in prep_data25.CLASSES[cls][0]


# ---------------------------------------------------------------- prep_data1k caption rules
def test_kw_covers_every_class():
    """prep_data1k.KW has one compilable regex per data25 class; SUB only names known classes."""
    assert set(prep_data1k.KW) == set(prep_data25.CLASSES)
    for p in prep_data1k.KW.values():
        re.compile(p)
    assert {c for pair in prep_data1k.SUB for c in pair} <= set(prep_data1k.KW)


@pytest.mark.parametrize("text,cls", [("A man is talking on the radio", "male_speech"), ("a woman sings", "female_singing"),
                                      ("a train passes by", "train"), ("a fire truck siren wails", "fire_engine_siren"),
                                      ("a subway train arrives", "subway"), ("a race car and a motorcycle", "race_car"),
                                      ("heavy rain falls", "rain"), ("someone uses a drill", "power_tool")])
def test_kw_examples_with_sub_resolution(text, cls):
    """Captions map to one class; SUB overlaps (fire engine vs truck/siren, subway vs train, race car vs motorcycle) resolve."""
    assert kw_hits(text) == {cls}


@pytest.mark.parametrize("text", ["a dog barks", "a train and a helicopter", "the training session"])
def test_kw_rejects_none_or_ambiguous(text):
    """No keyword, or two non-SUB classes, gives len(hit) != 1 (clip skipped); 'training' is not 'train'."""
    assert len(kw_hits(text)) != 1


# ---------------------------------------------------------------- wav -> mel workers
def _wav(path, secs, sr=SR, amp=0.5, channels=1, seed=0):
    t = np.arange(int(secs * sr)) / sr
    w = amp * np.sin(2 * np.pi * 440 * t)
    if channels > 1:
        w = np.stack([w] * channels, 1)
    sf.write(path, w.astype(np.float32), sr)
    return str(path)


@pytest.mark.parametrize("work", [lambda p: prep_data15.work((p, False)), prep_data1k.work], ids=["prep_data15", "prep_data1k"])
def test_work_ten_seconds_shape(tmp_path, work):
    """A 10 s 22.05 kHz clip -> fp16 mel [80, 861] with 861 valid frames."""
    out = work(_wav(tmp_path / "a.wav", 10))
    assert out[0].shape == (80, 861) and out[0].dtype == np.float16 and out[1] == 861


@pytest.mark.parametrize("work", [lambda p: prep_data15.work((p, False)), prep_data1k.work], ids=["prep_data15", "prep_data1k"])
def test_work_pads_short_clip_with_floor(tmp_path, work):
    """A 9.5 s clip (>= 9 s) is padded to 861 frames with LO; nfr is the number of real frames."""
    out = work(_wav(tmp_path / "a.wav", 9.5))
    nfr = int(9.5 * SR) // 256
    assert out[1] == nfr and out[0].shape == (80, 861)
    assert np.allclose(out[0][:, nfr:].astype(np.float32), LO, atol=1e-2)


@pytest.mark.parametrize("work", [lambda p: prep_data15.work((p, False)), prep_data1k.work], ids=["prep_data15", "prep_data1k"])
@pytest.mark.parametrize("case", ["too_short", "silent", "missing"])
def test_work_rejects(tmp_path, work, case):
    """< 9 s, near-silent (RMS < 1e-3) and unreadable files give None."""
    p = {"too_short": lambda: _wav(tmp_path / "a.wav", 8), "silent": lambda: _wav(tmp_path / "a.wav", 10, amp=1e-4),
         "missing": lambda: str(tmp_path / "nope.wav")}[case]()
    assert work(p) is None


def test_work_resamples_and_downmixes(tmp_path):
    """A 16 kHz stereo clip is mixed to mono and resampled to 22.05 kHz (861 frames for 10 s)."""
    out = prep_data1k.work(_wav(tmp_path / "a.wav", 10, sr=16000, channels=2))
    assert out[1] == 861


def test_work15_keep_wave(tmp_path):
    """prep_data15.work returns the 22.05 kHz wave only when keep=True, at most 10 s long and within [-1, 1]."""
    p = _wav(tmp_path / "a.wav", 11, amp=0.9)
    assert prep_data15.work((p, False))[3] is None
    w = prep_data15.work((p, True))[3]
    assert len(w) == 10 * SR and np.abs(w).max() <= 1.0


def test_work15_busy_continuous_vs_event(tmp_path):
    """busy is ~1 for a steady tone and small for one short loud event in quiet noise."""
    steady = prep_data15.work((_wav(tmp_path / "s.wav", 10), False))[2]
    rng = np.random.default_rng(0)
    w = 0.01 * rng.standard_normal(10 * SR); w[SR:2 * SR] += 0.8 * np.sin(2 * np.pi * 440 * np.arange(SR) / SR)
    sf.write(tmp_path / "e.wav", w.astype(np.float32), SR)
    event = prep_data15.work((str(tmp_path / "e.wav"), False))[2]
    assert steady > 0.9 and event < 0.3


# ---------------------------------------------------------------- CLAP shard loaders
@pytest.fixture
def clap_dir(tmp_path):
    """Two fake clap_embed_all shards (3 + 2 clips) and a 4-label labels.pt; clip k's best label is k % 4."""
    lab_emb = torch.eye(4)
    torch.save({"mids": ["/m/a", "/m/b", "/m/c", "/m/d"], "names": ["A", "B", "C", "D"], "emb": lab_emb}, tmp_path / "labels.pt")
    embs = torch.eye(4)[[0, 1, 2, 3, 0]] + 0.1 * torch.arange(4.0)  # ties broken: higher index = slightly better
    torch.save({"ids": ["x0", "x1", "x2"], "dir": ["d1", "d1", "d2"], "emb": embs[:3]}, tmp_path / "audio_0.pt")
    torch.save({"ids": ["y0", "y1"], "dir": ["d2", "d2"], "emb": embs[3:]}, tmp_path / "audio_1.pt")
    return tmp_path


def test_prep_data15_load_clap(clap_dir):
    """load_clap: (dir, id) -> row in shard order; rank is 1-based with rank 1 = most similar label."""
    lab = torch.load(clap_dir / "labels.pt")
    idx, rank = prep_data15.load_clap(str(clap_dir), lab)
    assert idx == {("d1", "x0"): 0, ("d1", "x1"): 1, ("d2", "x2"): 2, ("d2", "y0"): 3, ("d2", "y1"): 4}
    assert rank.shape == (5, 4) and rank.min() == 1 and rank.max() == 4
    assert [int(rank[k].argmin()) for k in range(5)] == [0, 1, 2, 3, 0]
    assert sorted(rank[0].tolist()) == [1, 2, 3, 4]


def test_prep_data1k_load_clap(clap_dir):
    """prep_data1k.load_clap returns the same index and the concatenated embeddings [N, D]."""
    idx, emb = prep_data1k.load_clap(str(clap_dir))
    assert len(idx) == 5 and idx[("d2", "y1")] == 4 and emb.shape == (5, 4)


def test_events_stats_load_matches_prep_data15(clap_dir):
    """events_stats.load (extracted with ast; the module itself runs at import) ranks like prep_data15.load_clap."""
    import glob
    lab = torch.load(clap_dir / "labels.pt")
    load = load_func("events_stats.py", "load", {"torch": torch, "glob": glob, "lab": lab})
    i1, r1 = load(str(clap_dir)); i2, r2 = prep_data15.load_clap(str(clap_dir), lab)
    assert i1 == i2 and torch.equal(r1, r2)
