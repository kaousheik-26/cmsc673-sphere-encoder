"""halfsphere: half-image completion and latent-geometry tools on a frozen Sphere Encoder 2 (backbone wrapper, geometry,
masks, Repaint, Ridge Map, Steer, metrics, run records).

Layout: this package lives in <repo>/04_video_generation/halfsphere and imports the shared SE2 package `sphere` from the
repository root. Put <repo>/04_video_generation on PYTHONPATH (or run from that folder); the repository root is added
to sys.path below so `import sphere` works without setting it too.
"""
import os.path as _osp
import sys as _sys

_REPO_ROOT = _osp.dirname(_osp.dirname(_osp.dirname(_osp.abspath(__file__))))  # <repo>, holds sphere/
if _REPO_ROOT not in _sys.path:
    _sys.path.append(_REPO_ROOT)
