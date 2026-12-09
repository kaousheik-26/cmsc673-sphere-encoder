"""SE3D: novel views of objects from a frozen Sphere Encoder 2 (data, geometry, evaluation, experiment routes).

Layout: this package lives in <repo>/03_3d_visualization/se3d and imports the shared SE2 package `sphere`
from the repository root. Run commands from <repo>/03_3d_visualization (e.g. `python -m se3d.routes...`);
the repository root is added to sys.path below so `import sphere` works without setting PYTHONPATH.
"""
import os.path as _osp
import sys as _sys

_REPO_ROOT = _osp.dirname(_osp.dirname(_osp.dirname(_osp.abspath(__file__))))  # <repo>, holds sphere/
if _REPO_ROOT not in _sys.path:
    _sys.path.append(_REPO_ROOT)
