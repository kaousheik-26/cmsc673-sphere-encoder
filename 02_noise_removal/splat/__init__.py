"""
splat: does the one-step latent fix remove gaussian splatting artifacts?

    colmap.py        reading a scene's colmap model (cameras, poses, points)
    training.py      gaussian splat setup and losses that need no rasterizer
    train_sparse.py  train splats from a few photos, render held-out views
    latent_check.py  the go/no-go check on the (render, photo) pairs
"""
