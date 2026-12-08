"""Unit tests for its_pairs.py: the PAIRS prompt table and pair_list() train / held-out split.

Usage: python -m pytest tests/test_its_pairs.py -q   (from audio_text/)
"""
import pytest

from its_pairs import PAIRS, pair_list


@pytest.fixture(scope="module")
def pairs():
    return pair_list()


def test_fourteen_classes():
    """PAIRS has the 14 event classes."""
    assert len(PAIRS) == 14


@pytest.mark.parametrize("cls", list(PAIRS))
def test_class_has_4_images_3_sounds(cls):
    """Every class has exactly 4 image prompts and 3 sound prompts, all distinct non-empty strings."""
    imgs, auds, _ = PAIRS[cls]
    assert len(imgs) == 4 and len(auds) == 3
    assert len(set(imgs)) == 4 and len(set(auds)) == 3
    assert all(isinstance(p, str) and p for p in imgs + auds)


@pytest.mark.parametrize("cls", list(PAIRS))
def test_imagenet_ids_valid(cls):
    """ImageNet ids are ints in [0, 1000) (the list may be empty)."""
    ids = PAIRS[cls][2]
    assert all(isinstance(i, int) and 0 <= i < 1000 for i in ids)


def test_counts(pairs):
    """84 train pairs (14 x 3 images x 2 sounds) and 14 held-out pairs."""
    tr, te = pairs
    assert len(tr) == 84 and len(te) == 14


def test_split_labels(pairs):
    """Every train dict says split='train', every held-out dict split='test'."""
    tr, te = pairs
    assert {p["split"] for p in tr} == {"train"} and {p["split"] for p in te} == {"test"}


def test_dict_keys(pairs):
    """Each pair dict has exactly cls / image_prompt / audio_prompt / split."""
    for p in pairs[0] + pairs[1]:
        assert set(p) == {"cls", "image_prompt", "audio_prompt", "split"}


def test_held_out_prompts_not_in_train(pairs):
    """Held-out image and sound prompts never occur in any train pair."""
    tr, te = pairs
    tr_img = {p["image_prompt"] for p in tr}; tr_aud = {p["audio_prompt"] for p in tr}
    for p in te:
        assert p["image_prompt"] not in tr_img and p["audio_prompt"] not in tr_aud


def test_held_out_is_last_prompts(pairs):
    """The held-out pair of a class is its 4th image prompt with its 3rd sound prompt."""
    for p in pairs[1]:
        imgs, auds, _ = PAIRS[p["cls"]]
        assert p["image_prompt"] == imgs[3] and p["audio_prompt"] == auds[2]


def test_six_train_pairs_per_class_unique(pairs):
    """Each class has 6 distinct (image, sound) train pairs."""
    tr = pairs[0]
    for c in PAIRS:
        combos = {(p["image_prompt"], p["audio_prompt"]) for p in tr if p["cls"] == c}
        assert len(combos) == 6


def test_order_image_major(pairs):
    """Within a class, train pairs are image-prompt major, sound-prompt minor; classes in PAIRS order."""
    tr = pairs[0]
    c0 = list(PAIRS)[0]; imgs, auds, _ = PAIRS[c0]
    assert [(p["image_prompt"], p["audio_prompt"]) for p in tr[:6]] == [(i, a) for i in imgs[:3] for a in auds[:2]]
    assert [p["cls"] for p in tr[::6]] == list(PAIRS)
    assert [p["cls"] for p in pairs[1]] == list(PAIRS)


def test_deterministic(pairs):
    """pair_list() returns the same lists on every call (pair ids are positions in it)."""
    assert pair_list() == pairs
