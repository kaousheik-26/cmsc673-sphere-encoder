"""Shared pytest setup for the audio_text unit tests.

Puts the audio_text/ folder on sys.path (so `import audiomel` etc. work) and forces Hugging Face libraries
offline so no test can trigger a download.
Usage: python -m pytest tests -q   (run from audio_text/)
"""
import os
import os.path as osp
import sys

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

AUDIO_TEXT = osp.dirname(osp.dirname(osp.abspath(__file__)))
if AUDIO_TEXT not in sys.path:
    sys.path.insert(0, AUDIO_TEXT)
