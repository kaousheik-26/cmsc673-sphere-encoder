"""
Camera adapter on the SE2 latent: one image -> novel views -> 3D object.

A frozen Sphere Encoder 2 (SE2) encodes one photo of an object to a 16x16 token grid; a
camera-conditioned transformer (model.LatentAdapter) moves the tokens to a new camera; the
frozen SE2 decoder renders the new view. orbit_gs.py optionally fits a 3D Gaussian splat to
the generated views.

Modules
    model.py    adapter networks (LatentAdapter, LatentMLP) and build_adapter / load_train_args
    data.py     multi-view object dataset and camera normalisation
    train.py    stage-1 / stage-2 training           (python -m se3d.routes.r3_adapter.train --help)
    eval.py     per-object held-out-view evaluation  (python -m se3d.routes.r3_adapter.eval --help)
    orbit.py    24-view orbit video vs the true mesh (python -m se3d.routes.r3_adapter.orbit --help)
    orbit_gs.py generated views -> splat -> 360 video (python -m se3d.routes.r3_adapter.orbit_gs --help)

See README.md in this folder for the method, data, commands and results.
"""
