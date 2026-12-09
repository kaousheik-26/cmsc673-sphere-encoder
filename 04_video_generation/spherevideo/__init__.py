"""spherevideo: image-to-video on the frozen Sphere Encoder 2 latent sphere (FrameNet / FrameFlow / RotNet, UCF-101 and
Animal Kingdom data, baselines).

Layout: this package lives in <repo>/04_video_generation/spherevideo next to `halfsphere` and imports the shared SE2
package `sphere` from the repository root. Put <repo>/04_video_generation on PYTHONPATH (or run from that folder); the
repository root is added to sys.path below so `import sphere` works without setting it too.
"""
import os.path as _osp
import sys as _sys

_REPO_ROOT = _osp.dirname(_osp.dirname(_osp.dirname(_osp.abspath(__file__))))  # <repo>, holds sphere/
if _REPO_ROOT not in _sys.path:
    _sys.path.append(_REPO_ROOT)
