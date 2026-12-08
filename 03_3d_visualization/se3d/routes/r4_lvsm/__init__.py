"""
R4: 2 posed images -> a new view of a scene (DL3DV), through the Sphere Encoder 2 (SE2) latent.

An LVSM decoder-only transformer (released LVSM weights as init) reads 2 posed input images (Plucker rays as camera
encoding) and the camera of a target view, and predicts the target view's SE2 latent (16 x 16 tokens x 384); the SE2
decoder renders it. Modules: model (network), data (DL3DV loading, poses, rays, view sampler), train, eval_unseen,
render, render_traj. See README.md in this folder for the commands.

    from se3d.routes.r4_lvsm.model import LVSMSphere
"""
