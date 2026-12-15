# Code map

Every code file of `se3d/`, with the first sentence of its header. Paths are relative to `se3d/`. Every file
starts with a longer header (what it does, how to run or import it, what it writes); scripts also print their
options with `python -m <module> --help`. Unit tests: [`../tests/README.md`](../tests/README.md).


## Task 1: one image → 3D object (`routes/r3_adapter/`)

| File | What it does | Test file |
|---|---|---|
| [`routes/r3_adapter/data.py`](../routes/r3_adapter/data.py) | Dataset and camera normalisation for the camera adapter. | [`test_r3_data.py`](../tests/test_r3_data.py) |
| [`routes/r3_adapter/eval.py`](../routes/r3_adapter/eval.py) | Per-object evaluation of a trained camera adapter on held-out views of one object. | [`test_r3_eval.py`](../tests/test_r3_eval.py) |
| [`routes/r3_adapter/model.py`](../routes/r3_adapter/model.py) | Camera adapter on the SE2 latent | [`test_r3_model.py`](../tests/test_r3_model.py) |
| [`routes/r3_adapter/orbit.py`](../routes/r3_adapter/orbit.py) | One photo -> 24-view orbit with a camera adapter (frozen SE2 encoder / decoder), scored against renders of the true GSO mesh. | [`test_r3_orbit.py`](../tests/test_r3_orbit.py) |
| [`routes/r3_adapter/orbit_gs.py`](../routes/r3_adapter/orbit_gs.py) | One photo -> many generated views -> 3D Gaussian splat -> smooth 360-degree video, scored against renders of the true GSO mesh (frozen SE2 encoder / decoder + camera adapter). | [`test_r3_orbit_gs.py`](../tests/test_r3_orbit_gs.py) |
| [`routes/r3_adapter/train.py`](../routes/r3_adapter/train.py) | Train the camera adapter (model.py) on top of a frozen SE2 encoder / decoder. | [`test_r3_train.py`](../tests/test_r3_train.py) |

## Task 2: scene from 2 posed views (`routes/r4_lvsm/`)

| File | What it does | Test file |
|---|---|---|
| [`routes/r4_lvsm/data.py`](../routes/r4_lvsm/data.py) | DL3DV scenes for R4, prepared exactly like LVSM's scene loader. | [`test_r4_data.py`](../tests/test_r4_data.py) |
| [`routes/r4_lvsm/eval_unseen.py`](../routes/r4_lvsm/eval_unseen.py) | Evaluate R4 models on DL3DV scenes that no model trained on (held-out test scenes). | [`test_r4_eval_unseen.py`](../tests/test_r4_eval_unseen.py) |
| [`routes/r4_lvsm/model.py`](../routes/r4_lvsm/model.py) | R4 model | [`test_r4_model.py`](../tests/test_r4_model.py) |
| [`routes/r4_lvsm/render.py`](../routes/r4_lvsm/render.py) | Video + image grid for one R4 model on one DL3DV scene, along the real camera path. | [`test_r4_render.py`](../tests/test_r4_render.py) |
| [`routes/r4_lvsm/render_traj.py`](../routes/r4_lvsm/render_traj.py) | Render NEW camera trajectories for a DL3DV scene from 2 input views with an R4 model (optionally with its jointly fine-tuned SE2 decoder). | [`test_r4_render_traj.py`](../tests/test_r4_render_traj.py) |
| [`routes/r4_lvsm/train.py`](../routes/r4_lvsm/train.py) | Train R4 (LVSM decoder-only -> SE2 latent -> SE2 decoder) on DL3DV scenes. | [`test_r4_train.py`](../tests/test_r4_train.py) |
| [`data/prep_dl3dv.py`](../data/prep_dl3dv.py) | DL3DV -> 256x256 training frames for R4, small enough to keep 1,000+ scenes (~7 MB each). | [`test_r4_prep_dl3dv.py`](../tests/test_r4_prep_dl3dv.py) |
| [`data/dl3dv_split.py`](../data/dl3dv_split.py) | Train / test split for the 10,000-scene R4 run. | [`test_r4_dl3dv_split.py`](../tests/test_r4_dl3dv_split.py) |

## Task 3: text → multi-view 3D object (`routes/r5_se3d/`)

| File | What it does | Test file |
|---|---|---|
| [`routes/r5_se3d/data.py`](../routes/r5_se3d/data.py) | SE3D data | [`test_se3d_data.py`](../tests/test_se3d_data.py), [`test_se3d_cli.py`](../tests/test_se3d_cli.py) |
| [`routes/r5_se3d/gs_consistency.py`](../routes/r5_se3d/gs_consistency.py) | 3D consistency of 12-view object sets, measured with a per-object 3D Gaussian Splatting (3DGS) fit. | [`test_se3d_gs_consistency.py`](../tests/test_se3d_gs_consistency.py), [`test_se3d_cli.py`](../tests/test_se3d_cli.py) |
| [`routes/r5_se3d/kid_dino.py`](../routes/r5_se3d/kid_dino.py) | KID (x1000; unbiased MMD^2 with the cubic polynomial kernel, se3d/eval/kid.py) between the samples of every scoreboard method and the 250 real held-out test objects, on the same DINOv3 features as the realism score (view | [`test_se3d_eval_tools.py`](../tests/test_se3d_eval_tools.py), [`test_se3d_cli.py`](../tests/test_se3d_cli.py) |
| [`routes/r5_se3d/merge_shards.py`](../routes/r5_se3d/merge_shards.py) | Merge the shard folders of one scoreboard method (<base>_sh{k}of{K}, written by scoreboard.py --shard k --nshard K) into <base> | [`test_se3d_eval_tools.py`](../tests/test_se3d_eval_tools.py), [`test_se3d_cli.py`](../tests/test_se3d_cli.py) |
| [`routes/r5_se3d/model.py`](../routes/r5_se3d/model.py) | SE3D networks | [`test_se3d_model.py`](../tests/test_se3d_model.py), [`test_se3d_cli.py`](../tests/test_se3d_cli.py) |
| [`routes/r5_se3d/pick_best.py`](../routes/r5_se3d/pick_best.py) | Pick the best generations of a caption-conditioned scoreboard row (CPU). | [`test_se3d_eval_tools.py`](../tests/test_se3d_eval_tools.py), [`test_se3d_cli.py`](../tests/test_se3d_cli.py) |
| [`routes/r5_se3d/render_picked.py`](../routes/r5_se3d/render_picked.py) | Render picked scoreboard samples (no new sampling) | [`test_se3d_cli.py`](../tests/test_se3d_cli.py) |
| [`routes/r5_se3d/sample.py`](../routes/r5_se3d/sample.py) | SE3D sampling | [`test_se3d_sample.py`](../tests/test_se3d_sample.py), [`test_se3d_cli.py`](../tests/test_se3d_cli.py) |
| [`routes/r5_se3d/scoreboard.py`](../routes/r5_se3d/scoreboard.py) | SE3D scoreboard | [`test_se3d_scoreboard.py`](../tests/test_se3d_scoreboard.py), [`test_se3d_cli.py`](../tests/test_se3d_cli.py) |
| [`routes/r5_se3d/show.py`](../routes/r5_se3d/show.py) | Text-to-3D showcase of a caption-conditioned SE3D checkpoint. | [`test_se3d_cli.py`](../tests/test_se3d_cli.py) |
| [`routes/r5_se3d/textmatch.py`](../routes/r5_se3d/textmatch.py) | Text match of caption-conditioned scoreboard rows (CPU) | [`test_se3d_eval_tools.py`](../tests/test_se3d_eval_tools.py), [`test_se3d_cli.py`](../tests/test_se3d_cli.py) |
| [`routes/r5_se3d/train.py`](../routes/r5_se3d/train.py) | Train SE3D (the object-level sphere encoder) with the Sphere Encoder recipe. | [`test_se3d_train.py`](../tests/test_se3d_train.py), [`test_se3d_cli.py`](../tests/test_se3d_cli.py) |
| [`train/ft_decoder_obj.py`](../train/ft_decoder_obj.py) | Fine-tune the SE2 DECODER on G-Objaverse ring views (the SE2 encoder stays frozen). | [`test_se3d_ft_decoder.py`](../tests/test_se3d_ft_decoder.py), [`test_se3d_cli.py`](../tests/test_se3d_cli.py) |
| [`data/prep_objaverse.py`](../data/prep_objaverse.py) | Large object set for the latent search | [`test_data_prep_objaverse.py`](../tests/test_data_prep_objaverse.py) |
| [`data/caption_embed.py`](../data/caption_embed.py) | CLIP ViT-L/14 text embeddings for object captions, used as the SE3D `--cond` input. | [`test_data_caption_embed.py`](../tests/test_data_caption_embed.py) |

## Shared: SE2 access (`se2/`)

| File | What it does | Test file |
|---|---|---|
| [`se2/sphere_ops.py`](../se2/sphere_ops.py) | Operations on the SE2 latent sphere and on its 16x16 token grid. | [`test_se2_sphere_ops.py`](../tests/test_se2_sphere_ops.py) |
| [`se2/wrapper.py`](../se2/wrapper.py) | Thin, gradient-capable API over the released Sphere Encoder 2 model (sphere.model.G1). | [`test_se2_wrapper.py`](../tests/test_se2_wrapper.py) |

## Shared: geometry, 3D Gaussian splats, metrics

| File | What it does | Test file |
|---|---|---|
| [`geometry/cameras.py`](../geometry/cameras.py) | Camera utilities. | [`test_geometry_cameras.py`](../tests/test_geometry_cameras.py) |
| [`geometry/depth.py`](../geometry/depth.py) | Monocular depth (MoGe-2) + alignment helpers. | [`test_geometry_depth.py`](../tests/test_geometry_depth.py) |
| [`geometry/pointcloud.py`](../geometry/pointcloud.py) | Running colored point cloud for autoregressive warp-and-fill (R1) | [`test_geometry_pointcloud.py`](../tests/test_geometry_pointcloud.py) |
| [`geometry/render_mesh.py`](../geometry/render_mesh.py) | Textured-mesh renderer (nvdiffrast) for Google Scanned Objects. | [`test_geometry_render_mesh.py`](../tests/test_geometry_render_mesh.py) |
| [`geometry/warp.py`](../geometry/warp.py) | Forward warping with a z-buffer, mask hygiene and hole pre-fill (R1 / P4 / P5). | [`test_geometry_warp.py`](../tests/test_geometry_warp.py) |
| [`gs/fit_gsplat.py`](../gs/fit_gsplat.py) | Fast object-level 3D Gaussian Splatting fit with gsplat (Phase-0 / R1 / eval harness). | [`test_gs_fit_gsplat.py`](../tests/test_gs_fit_gsplat.py) |
| [`gs/gt_ceiling.py`](../gs/gt_ceiling.py) | Phase 0a gate | [`test_gs_gt_ceiling.py`](../tests/test_gs_gt_ceiling.py) |
| [`eval/gs_video.py`](../eval/gs_video.py) | Side-by-side videos (true \| ours ...) and a Gaussian-splat fit on GENERATED views. | [`test_eval_gs_video.py`](../tests/test_eval_gs_video.py) |
| [`eval/kid.py`](../eval/kid.py) | Small-sample KID (unbiased MMD^2, cubic polynomial kernel) on Inception-v3 pool features (torch-fidelity's FID Inception). | [`test_eval_kid.py`](../tests/test_eval_kid.py) |
| [`eval/metrics.py`](../eval/metrics.py) | Image metrics. | [`test_eval_metrics.py`](../tests/test_eval_metrics.py) |

## Shared: other data preparation (`data/`)

| File | What it does | Test file |
|---|---|---|
| [`data/align_gso30.py`](../data/align_gso30.py) | Find, per GSO30 object, the mesh orientation that reproduces SyncDreamer's renders. | [`test_data_align_gso30.py`](../tests/test_data_align_gso30.py) |
| [`data/images.py`](../data/images.py) | Small image helpers. | [`test_data_images.py`](../tests/test_data_images.py) |
| [`data/prep_co3d_dev.py`](../data/prep_co3d_dev.py) | Real-photo part of the dev set | [`test_data_prep_co3d_dev.py`](../tests/test_data_prep_co3d_dev.py) |
| [`data/render_gso.py`](../data/render_gso.py) | Render GSO objects with nvdiffrast for the se3d harness. | [`test_data_render_gso.py`](../tests/test_data_render_gso.py) |
| [`data/render_object_views.py`](../data/render_object_views.py) | Render one GSO object from N random cameras (azimuth U[0,360), elevation U[-10,60], radius 1.5, SyncDreamer intrinsics). | [`test_data_render_object_views.py`](../tests/test_data_render_object_views.py) |
| [`data/render_train_views.py`](../data/render_train_views.py) | Training views for the reconstruction-regime decoder fine-tune and other trained parts | [`test_data_render_train_views.py`](../tests/test_data_render_train_views.py) |

## Early routes 1 and 2 (`routes/r1_*.py`, `routes/r2_*.py`) and probes

| File | What it does | Test file |
|---|---|---|
| [`routes/r1_protocols.py`](../routes/r1_protocols.py) | Route 1 (warp-and-fill, se3d/routes/r1_warp_fill.py) on the evaluation protocols. | [`test_r1_protocols.py`](../tests/test_r1_protocols.py) |
| [`routes/r1_warp_fill.py`](../routes/r1_warp_fill.py) | Route R1 | [`test_r1_warp_fill.py`](../tests/test_r1_warp_fill.py) |
| [`routes/r2_analysis.py`](../routes/r2_analysis.py) | Route 2 analyses A1-A6 over a finished r2_latent_search run (results.json + zstar/). | [`test_r2_analysis.py`](../tests/test_r2_analysis.py) |
| [`routes/r2_delta_model.py`](../routes/r2_delta_model.py) | Learn the latent move for a camera change and apply it to UNSEEN objects. | [`test_r2_delta_model.py`](../tests/test_r2_delta_model.py) |
| [`routes/r2_delta_scale.py`](../routes/r2_delta_scale.py) | Learn the latent move for a camera change from the large latent-search run (r2_search_scale.py parts | [`test_r2_delta_scale.py`](../tests/test_r2_delta_scale.py) |
| [`routes/r2_delta_vis.py`](../routes/r2_delta_vis.py) | Pictures + short videos for the learned latent move (r2_delta_scale.py model) on UNSEEN objects. | [`test_r2_delta_vis.py`](../tests/test_r2_delta_vis.py) |
| [`routes/r2_latent_search.py`](../routes/r2_latent_search.py) | Route 2 | [`test_r2_latent_search.py`](../tests/test_r2_latent_search.py) |
| [`routes/r2_linear.py`](../routes/r2_linear.py) | Route 2, analysis A4 | [`test_r2_linear.py`](../tests/test_r2_linear.py) |
| [`routes/r2_move_net.py`](../routes/r2_move_net.py) | Camera-conditioned network that moves an SE2 latent to a new camera (the learned latent move of the latent search, r2_delta_model.py / r2_delta_scale.py), on SE2's 16x16 DINOv3 token grid. | [`test_r2_move_net.py`](../tests/test_r2_move_net.py) |
| [`routes/r2_pattern.py`](../routes/r2_pattern.py) | Is there a shared, learnable pattern in the latent moves that show a new camera? Input | [`test_r2_pattern.py`](../tests/test_r2_pattern.py) |
| [`routes/r2_scale_analysis.py`](../routes/r2_scale_analysis.py) | Pattern analysis of the large latent search (r2_search_scale.py parts; G-Objaverse azimuth steps +15/+45/+90/-15/-45/-90 deg from view 0). | [`test_r2_scale_analysis.py`](../tests/test_r2_scale_analysis.py) |
| [`routes/r2_search_scale.py`](../routes/r2_search_scale.py) | Latent search at scale (many objects, few fixed camera steps each), for pattern analysis. | [`test_r2_search_scale.py`](../tests/test_r2_search_scale.py) |
| [`routes/r2_video.py`](../routes/r2_video.py) | Route 2 (latent search) as a video (ORACLE | [`test_r2_video.py`](../tests/test_r2_video.py) |
| [`probes/depth_check.py`](../probes/depth_check.py) | Single-object depth diagnostic | [`test_probes_depth_check.py`](../tests/test_probes_depth_check.py) |
| [`probes/p4_token_warp.py`](../probes/p4_token_warp.py) | Probe P4 | [`test_probes_p4_token_warp.py`](../tests/test_probes_p4_token_warp.py) |
| [`probes/p5_projection.py`](../probes/p5_projection.py) | Probe P5 | [`test_probes_p5_projection.py`](../tests/test_probes_p5_projection.py) |
| [`probes/r1_depth_debug.py`](../probes/r1_depth_debug.py) | Analyse Route 1 `--save_views` dumps | [`test_probes_r1_depth_debug.py`](../tests/test_probes_r1_depth_debug.py) |
| [`probes/scale_check.py`](../probes/scale_check.py) | Which single-image rule recovers the depth scale relative to a known orbit (camera looks at the object centre from distance R = 1.5)? For each GSO object's source view (dev_orbit az 0) | [`test_probes_scale_check.py`](../tests/test_probes_scale_check.py) |
