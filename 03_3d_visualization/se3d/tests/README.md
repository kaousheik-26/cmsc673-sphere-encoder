# Unit tests

```bash
python -m pytest se3d/tests -q                         # everything (CPU, under a minute)
python -m pytest se3d/tests/test_se3d_model.py -q      # one file
python -m pytest se3d/tests -q -m gpu                  # only the tests that need a CUDA GPU
```

- **Scope.** One test file per code file. Each test checks one function or class on a tiny synthetic input
  (shapes, known values, invariants such as "every latent lies on its sphere" or "a zero-initialised branch
  changes nothing"). No test runs a whole training or evaluation pipeline.
- **Speed and needs.** Tests need no dataset, no download and no GPU.
- **GPU tests.** Tests marked `@pytest.mark.gpu` (3D Gaussian splats, mesh rendering) are skipped without
  CUDA (see `conftest.py`).
- **Weight tests.** Tests that load real checkpoints are skipped when the files are missing.
- **Seeds.** `conftest.py` puts `03_3d_visualization/` and the repository root on the import path and fixes the random seeds.
- **Validation.** Beyond the unit tests, each refactor was checked by comparing old and new code on the real
  checkpoints: the outputs are identical.

| Test file | Tests | What it covers |
|---|---|---|
| [`test_data_align_gso30.py`](test_data_align_gso30.py) | 4 | Unit tests for se3d/data/align_gso30.py (rotation candidates and the coarse-to-fine search). |
| [`test_data_caption_embed.py`](test_data_caption_embed.py) | 3 | Unit tests for se3d/data/caption_embed.py (CLI defaults and the batched embedding loop). |
| [`test_data_images.py`](test_data_images.py) | 1 | Unit tests for se3d/data/images.py (RGBA loading with white compositing). |
| [`test_data_prep_co3d_dev.py`](test_data_prep_co3d_dev.py) | 8 | Unit tests for se3d/data/prep_co3d_dev.py (CO3D camera conversion, depth decoding, rotation angle, object crop, frame filtering and view choice), on tiny synthetic files. |
| [`test_data_prep_objaverse.py`](test_data_prep_objaverse.py) | 8 | Unit tests for se3d/data/prep_objaverse.py (camera conversion, license order, --views parsing, retrying fetch and the per-object download), with fake HTTP; no network. |
| [`test_data_render_gso.py`](test_data_render_gso.py) | 4 | Unit tests for se3d/data/render_gso.py (protocol cameras and the per-object writer, with a fake renderer). |
| [`test_data_render_object_views.py`](test_data_render_object_views.py) | 2 | Unit tests for se3d/data/render_object_views.py (seeded camera sampling). |
| [`test_data_render_train_views.py`](test_data_render_train_views.py) | 3 | Unit tests for se3d/data/render_train_views.py (sharding and seeded camera sampling). |
| [`test_eval_gs_video.py`](test_eval_gs_video.py) | 4 | Unit tests for se3d/eval/gs_video.py (visual-hull GS init points, side-by-side panel video). |
| [`test_eval_kid.py`](test_eval_kid.py) | 3 | Unit tests for se3d/eval/kid.py (unbiased KID estimator). |
| [`test_eval_metrics.py`](test_eval_metrics.py) | 7 | Unit tests for se3d/eval/metrics.py (PSNR, SSIM, LPIPS, all_metrics). |
| [`test_geometry_cameras.py`](test_geometry_cameras.py) | 11 | Unit tests for se3d/geometry/cameras.py (look-at / orbit cameras, intrinsics, projection, normalisation). |
| [`test_geometry_depth.py`](test_geometry_depth.py) | 8 | Unit tests for se3d/geometry/depth.py (FOV from K, depth alignment, harmonic fill, depth fusion). |
| [`test_geometry_pointcloud.py`](test_geometry_pointcloud.py) | 5 | Unit tests for se3d/geometry/pointcloud.py (flying-pixel edge filter, running point cloud). |
| [`test_geometry_render_mesh.py`](test_geometry_render_mesh.py) | 5 | Unit tests for se3d/geometry/render_mesh.py (textured OBJ loading, view saving, nvdiffrast render). |
| [`test_geometry_warp.py`](test_geometry_warp.py) | 11 | Unit tests for se3d/geometry/warp.py (z-buffer splat, forward warp, mask hygiene, pre-fill modes). |
| [`test_gs_fit_gsplat.py`](test_gs_fit_gsplat.py) | 7 | Unit tests for se3d/gs/fit_gsplat.py (init helpers, RGB-D unprojection, tiny gsplat fit). |
| [`test_gs_gt_ceiling.py`](test_gs_gt_ceiling.py) | 4 | Unit tests for se3d/gs/gt_ceiling.py (CLI defaults, view loading, per-object averaging). |
| [`test_probes_depth_check.py`](test_probes_depth_check.py) | 3 | Unit tests for se3d/probes/depth_check.py (per-view depth error statistics). |
| [`test_probes_p4_token_warp.py`](test_probes_p4_token_warp.py) | 3 | Unit tests for se3d/probes/p4_token_warp.py (target-token -> source-token mapping with GT depth). |
| [`test_probes_p5_projection.py`](test_probes_p5_projection.py) | 3 | Unit tests for se3d/probes/p5_projection.py (the warp + hygiene + pre-fill input builder, on CPU). |
| [`test_probes_r1_depth_debug.py`](test_probes_r1_depth_debug.py) | 2 | Unit tests for se3d/probes/r1_depth_debug.py (AbsRel and the dump analysis on tiny synthetic dumps). |
| [`test_probes_scale_check.py`](test_probes_scale_check.py) | 2 | Unit tests for se3d/probes/scale_check.py (candidate depth-scale rules on a synthetic plane). |
| [`test_r1_protocols.py`](test_r1_protocols.py) | 4 | Unit tests for se3d/routes/r1_protocols.py |
| [`test_r1_warp_fill.py`](test_r1_warp_fill.py) | 12 | Unit tests for se3d/routes/r1_warp_fill.py |
| [`test_r2_analysis.py`](test_r2_analysis.py) | 4 | Unit tests for se3d/routes/r2_analysis.py |
| [`test_r2_delta_model.py`](test_r2_delta_model.py) | 3 | Unit tests for se3d/routes/r2_delta_model.py |
| [`test_r2_delta_scale.py`](test_r2_delta_scale.py) | 5 | Unit tests for se3d/routes/r2_delta_scale.py |
| [`test_r2_delta_vis.py`](test_r2_delta_vis.py) | 3 | Unit tests for se3d/routes/r2_delta_vis.py |
| [`test_r2_latent_search.py`](test_r2_latent_search.py) | 4 | Unit tests for se3d/routes/r2_latent_search.py |
| [`test_r2_linear.py`](test_r2_linear.py) | 4 | Unit tests for se3d/routes/r2_linear.py |
| [`test_r2_move_net.py`](test_r2_move_net.py) | 6 | Unit tests for se3d/routes/r2_move_net.py |
| [`test_r2_pattern.py`](test_r2_pattern.py) | 4 | Unit tests for se3d/routes/r2_pattern.py |
| [`test_r2_scale_analysis.py`](test_r2_scale_analysis.py) | 2 | Unit tests for se3d/routes/r2_scale_analysis.py |
| [`test_r2_search_scale.py`](test_r2_search_scale.py) | 2 | Unit tests for se3d/routes/r2_search_scale.py |
| [`test_r2_video.py`](test_r2_video.py) | 1 | Command-line test for se3d/routes/r2_video.py (a one-off GPU demo |
| [`test_r3_data.py`](test_r3_data.py) | 17 | Unit tests for se3d/routes/r3_adapter/data.py (dataset and camera normalisation). |
| [`test_r3_eval.py`](test_r3_eval.py) | 15 | Unit tests for se3d/routes/r3_adapter/eval.py (pair selection, middle camera, scoring helpers, cycle refinement). |
| [`test_r3_model.py`](test_r3_model.py) | 32 | Unit tests for se3d/routes/r3_adapter/model.py (camera adapter networks). |
| [`test_r3_orbit.py`](test_r3_orbit.py) | 9 | Unit tests for se3d/routes/r3_adapter/orbit.py (camera re-expression, batched view prediction, video frame layout). |
| [`test_r3_orbit_gs.py`](test_r3_orbit_gs.py) | 11 | Unit tests for se3d/routes/r3_adapter/orbit_gs.py (camera rings and path, ground-truth mesh choice, metric aggregation, SE2 projector, splat rendering). |
| [`test_r3_train.py`](test_r3_train.py) | 19 | Unit tests for se3d/routes/r3_adapter/train.py (losses, options, dataset set-up, one step). |
| [`test_r4_data.py`](test_r4_data.py) | 27 | Unit tests for se3d/routes/r4_lvsm/data.py (DL3DV loading, pose normalisation, Plucker rays, view sampler). |
| [`test_r4_dl3dv_split.py`](test_r4_dl3dv_split.py) | 6 | Unit tests for se3d/data/dl3dv_split.py (indoor / outdoor labels, test candidates, the split itself, CLI defaults). |
| [`test_r4_eval_unseen.py`](test_r4_eval_unseen.py) | 6 | Unit tests for the helpers of se3d/routes/r4_lvsm/eval_unseen.py (CLI defaults, sample order, result summary). |
| [`test_r4_model.py`](test_r4_model.py) | 20 | Unit tests for se3d/routes/r4_lvsm/model.py (LVSMSphere and load_lvsm). |
| [`test_r4_prep_dl3dv.py`](test_r4_prep_dl3dv.py) | 6 | Unit tests for se3d/data/prep_dl3dv.py (scene order, scene conversion, CLI defaults). |
| [`test_r4_render.py`](test_r4_render.py) | 4 | Unit tests for the helpers of se3d/routes/r4_lvsm/render.py (CLI defaults, frame window, metric split). |
| [`test_r4_render_traj.py`](test_r4_render_traj.py) | 17 | Unit tests for the camera helpers of se3d/routes/r4_lvsm/render_traj.py (normalisation, rotation interpolation, look-at, trajectories, reference frames, CLI defaults). |
| [`test_r4_train.py`](test_r4_train.py) | 11 | Unit tests for the helpers of se3d/routes/r4_lvsm/train.py (CLI defaults, scene filter, optimiser groups, activation checkpointing, losses, cached target latents). |
| [`test_se2_sphere_ops.py`](test_se2_sphere_ops.py) | 13 | Unit tests for se3d/se2/sphere_ops.py (sphere geometry and token-grid helpers). |
| [`test_se2_wrapper.py`](test_se2_wrapper.py) | 12 | Unit tests for se3d/se2/wrapper.py (checkpoint lookup, label/angle handling, sphere rotations). |
| [`test_se3d_cli.py`](test_se3d_cli.py) | 2 | Command-line checks for every SE3D entry point (se3d/routes/r5_se3d/*.py, se3d/train/ft_decoder_obj.py) |
| [`test_se3d_data.py`](test_se3d_data.py) | 8 | Unit tests for se3d/routes/r5_se3d/data.py (object folders, views, splits). |
| [`test_se3d_eval_tools.py`](test_se3d_eval_tools.py) | 6 | Unit tests for the SE3D evaluation tools |
| [`test_se3d_ft_decoder.py`](test_se3d_ft_decoder.py) | 2 | Unit tests for se3d/train/ft_decoder_obj.py (SE2 decoder fine-tune) |
| [`test_se3d_gs_consistency.py`](test_se3d_gs_consistency.py) | 7 | Unit tests for se3d/routes/r5_se3d/gs_consistency.py (cameras, view picking, image rows; the 3DGS fit itself is a GPU test). |
| [`test_se3d_model.py`](test_se3d_model.py) | 12 | Unit tests for se3d/routes/r5_se3d/model.py (SE3D networks). |
| [`test_se3d_sample.py`](test_se3d_sample.py) | 7 | Unit tests for se3d/routes/r5_se3d/sample.py (sampling loop, guidance, selection helpers). |
| [`test_se3d_scoreboard.py`](test_se3d_scoreboard.py) | 3 | Unit tests for the helpers of se3d/routes/r5_se3d/scoreboard.py (masked PSNR, sharding, folder names). |
| [`test_se3d_train.py`](test_se3d_train.py) | 5 | Unit tests for the helpers of se3d/routes/r5_se3d/train.py (lr schedule, noise rotation, caption table, EMA, command line). |

Shared test helpers:

| File | What it provides |
|---|---|
| [`conftest.py`](conftest.py) | Shared pytest configuration for the se3d unit tests. |
| [`r3_fakes.py`](r3_fakes.py) | Small CPU stand-ins shared by the camera-adapter tests (se3d/tests/test_r3_*.py). |
| [`se3d_fakes.py`](se3d_fakes.py) | Small fakes shared by the SE3D unit tests (se3d/tests/test_se3d_*.py) |
