"""
sphere_ir: image restoration with a pretrained sphere encoder.

the shared library behind the experiment scripts in inverse/, baselines/ and
splat/. each module does one job, and none imports an experiment script:

    tasks          the damage types studied, with every setting they share
    degradations   the damage models: forward, adjoint, exact data step, undo
    model          loading a checkpoint, encoding and decoding images
    restoration    the restoration loop and the one-step latent fix
    latents        latent-space math: unit norm, shifts, angles, consistency
    data           picking and loading flowers-102 images
    metrics        psnr, ssim and lpips against the clean image
    figures        labeled comparison figures and image grids

sphere_ir lives in 02_image_restoration/ and imports the shared sphere package
from the repository root, so both go on sys.path.

usage (from a script in a subfolder of 02_image_restoration/):
    import os.path as osp, sys
    GROUP = osp.dirname(osp.dirname(osp.abspath(__file__)))  # 02_image_restoration
    sys.path[:0] = [GROUP, osp.dirname(GROUP)]               # + repository root
    from sphere_ir import degradations, model, restoration
"""
