# 03 · 3D visualization with the SE2 latent

3D tasks built on top of a frozen Sphere Encoder 2 latent, all in the [`se3d/`](se3d/) package:

| # | Task | Code | Results |
|---|---|---|---|
| 1 | One image → 3D object (novel views + 3D Gaussian splat) | [`se3d/routes/r3_adapter/`](se3d/routes/r3_adapter/) | [`se3d/results/one_image_to_3d/`](se3d/results/one_image_to_3d/) |
| 2 | Scene from 2 posed views (DL3DV) | [`se3d/routes/r4_lvsm/`](se3d/routes/r4_lvsm/) | [`se3d/results/scene_two_views/`](se3d/results/scene_two_views/) |
| 3 | Text → multi-view 3D object (SE3D) | [`se3d/routes/r5_se3d/`](se3d/routes/r5_se3d/) | [`se3d/results/text_to_3d/`](se3d/results/text_to_3d/) |

The user guide, setup and headline results are in [`se3d/README.md`](se3d/README.md).

## Running

Run commands from **this folder** (it contains the `se3d` package; the root `sphere` package is found automatically):

```bash
cd 03_3d_visualization
python -m se3d.routes.r3_adapter.orbit_gs --help
python -m pytest se3d/tests -q            # unit tests (CPU)
```
