# Scene reconstruction from 2 posed views (DL3DV)

An LVSM-style transformer predicts the **SE2 latent of a new view** of a scene from **2 posed input images**;
the SE2 decoder turns the latent into the image. The final model fine-tunes the transformer and the SE2 decoder
together. Code: [`se3d/routes/r4_lvsm/`](../../routes/r4_lvsm/).

- **Training data:** 9,649 DL3DV-10K scenes at 256 × 256 resolution.
- **Test set:** 250 held-out scenes (never used in training). Per scene: 2 samples, inputs 60 frames apart,
  6 target views between them.
- **LVSM** = the released LVSM model (same 2 inputs), which renders pixels directly.

## Results (250 held-out scenes)

| method | PSNR (dB) ↑ | LPIPS ↓ |
|---|---|---|
| **ours: transformer + fine-tuned SE2 decoder (final, 30K joint steps)** | 18.45 | 0.319 |
| ours: transformer only, released SE2 decoder (100K steps) | 18.15 | 0.331 |
| LVSM released (pixels) | 16.98 | 0.450 |
| copy the nearer input | 12.50 | 0.545 |
| SE2 re-draw of the true view (reference) | 20.40 | 0.221 |

"SE2 re-draw" encodes and decodes the true target view with SE2, so it is the best a model that predicts SE2
latents (with this decoder) can do. All numbers, with per-scene values: [`metrics_heldout250.json`](metrics_heldout250.json).

## New camera paths (final model)

The final model renders 5 camera paths for 8 held-out scenes, all from the same 2 input images.

- **path:** along the input camera path, extended 25% past both inputs.
- **pan:** sideways, ±0.5 × the distance between the inputs.
- **dolly:** forward and back, ±0.4 × the input distance.
- **orbit:** ±15° around a point in front of the cameras.
- **spiral:** a small circle plus a slight push-in.

Each video shows: input view 1 · input view 2 · one panel per path. Training only asked for views between the
two inputs, so pan, dolly, orbit and spiral test extrapolation. Scenes 1–4 are among the best scenes on the
standard test; scenes 5–8 are among the scenes where the margin over LVSM is largest.

| # | DL3DV scene | standard test | video |
|---|---|---|---|
| 1 | `4K/b6971e10a8bdf5dc0752b79b3bf7e9f67a656448e3ecb19f09a56961abed8bd1` | one of our 4 best scenes · standard test: ours 31.2 dB, LVSM 32.1 dB | [video](trajectories/scene_00.mp4) |
| 2 | `10K/ab91a80fb3d08bd403d6ca496ab78d6b55af904bcbb0d1e9dd57abd695ff5d81` | one of our 4 best scenes · standard test: ours 31.3 dB, LVSM 32.9 dB | [video](trajectories/scene_01.mp4) |
| 3 | `8K/1bc4dc3b5ed48023e62345eb4f962ea76b6ec49450e3a4dbd96c1612373c0c95` | one of our 4 best scenes · standard test: ours 29.0 dB, LVSM 29.9 dB | [video](trajectories/scene_02.mp4) |
| 4 | `2K/65a3a68ed84bec8c552eaceaed40d9efa62900288afe9b57bd7425617fe6f6d0` | one of our 4 best scenes · standard test: ours 27.8 dB, LVSM 28.2 dB | [video](trajectories/scene_03.mp4) |
| 5 | `3K/ddb01f2d038f0dac4b7698af0ae100f9654355e0c249466b0969623fbbd471a2` | one of the 4 scenes where we beat LVSM most · standard test: ours 19.5 dB, LVSM 11.2 dB | [video](trajectories/scene_04.mp4) |
| 6 | `3K/785fc27e01679d03934ac0601acf26c54f474ccc23bb313a111f56ff6d4cbdc3` | one of the 4 scenes where we beat LVSM most · standard test: ours 16.0 dB, LVSM 7.8 dB | [video](trajectories/scene_05.mp4) |
| 7 | `9K/4a4e103c8b176eca6f465e02506bf257869cb3e1db9caeaef1e8e5f0468058bd` | one of the 4 scenes where we beat LVSM most · standard test: ours 19.9 dB, LVSM 11.7 dB | [video](trajectories/scene_06.mp4) |
| 8 | `4K/88e8c9b9d50305d4c35e9f918527b4b4c2a5f69651fe63678278aa4c0fa122c9` | one of the 4 scenes where we beat LVSM most · standard test: ours 16.9 dB, LVSM 9.4 dB | [video](trajectories/scene_07.mp4) |

## Per-scene videos (transformer-only model, 100K steps)

These lists were rendered with the transformer-only model (released SE2 decoder; 18.15 dB / 0.331 on the
250 held-out scenes). Video panels: input 1 · input 2 · true view · ours · LVSM, along the scene's real camera
path. PSNR / LPIPS are over the rendered target frames of that scene.

### A. Our 20 best held-out scenes (ranked by our PSNR)

| # | DL3DV scene | input frames | ours PSNR / LPIPS | LVSM PSNR / LPIPS | ours − LVSM (dB) | files |
|---|---|---|---|---|---|---|
| 1 | `4K/b6971e10a8bdf5dc0752b79b3bf7e9f67a656448e3ecb19f09a56961abed8bd1` | 88, 118 | 27.0 / 0.185 | 28.3 / 0.201 | -1.2 | [video](scenes/u03.mp4) · [frame](scenes/u03.jpg) |
| 2 | `10K/ab91a80fb3d08bd403d6ca496ab78d6b55af904bcbb0d1e9dd57abd695ff5d81` | 72, 102 | 27.0 / 0.154 | 25.7 / 0.203 | +1.2 | [video](scenes/u00.mp4) · [frame](scenes/u00.jpg) |
| 3 | `8K/1bc4dc3b5ed48023e62345eb4f962ea76b6ec49450e3a4dbd96c1612373c0c95` | 62, 92 | 26.7 / 0.132 | 29.8 / 0.130 | -3.1 | [video](scenes/u01.mp4) · [frame](scenes/u01.jpg) |
| 4 | `5K/b9d4aaac9c31c09813f534dbdd3b6fc4846e5ebe2a7a88830f1173afdb68be04` | 66, 96 | 25.7 / 0.159 | 25.6 / 0.166 | +0.1 | [video](scenes/u21.mp4) · [frame](scenes/u21.jpg) |
| 5 | `7K/2c8c854478d6847215dc34b3528039ae5c077dd9826fa8d74a26fb399b90f9fb` | 88, 118 | 25.5 / 0.210 | 25.4 / 0.249 | +0.1 | [video](scenes/u26.mp4) · [frame](scenes/u26.jpg) |
| 6 | `2K/dd3f7b257dfed138513c97e22367fcefd26765c382c38ada550db3adbc3dea70` | 65, 95 | 24.8 / 0.143 | 28.5 / 0.131 | -3.7 | [video](scenes/u07.mp4) · [frame](scenes/u07.jpg) |
| 7 | `2K/65a3a68ed84bec8c552eaceaed40d9efa62900288afe9b57bd7425617fe6f6d0` | 72, 102 | 24.7 / 0.170 | 26.0 / 0.172 | -1.3 | [video](scenes/u02.mp4) · [frame](scenes/u02.jpg) |
| 8 | `9K/95db12bc645f48f1f4e5f16098d7316e1f7eb057712957e7522d59218823d7c1` | 65, 95 | 24.6 / 0.195 | 26.6 / 0.185 | -2.0 | [video](scenes/u09.mp4) · [frame](scenes/u09.jpg) |
| 9 | `2K/a55e9c6566c81836ee333910d8fa923d6f86496db6dc2f44373ea52220d84b61` | 64, 94 | 24.5 / 0.148 | 32.2 / 0.072 | -7.7 | [video](scenes/u04.mp4) · [frame](scenes/u04.jpg) |
| 10 | `7K/3a6e6469c146fcb4924d9ddb962f2156a94cb836a93609b87dff68ce70cd1970` | 61, 91 | 24.1 / 0.225 | 25.3 / 0.217 | -1.2 | [video](scenes/u16.mp4) · [frame](scenes/u16.jpg) |
| 11 | `5K/095e1e88a6bba1aecb23259311be04f3051505f3b0536b3340f8c546b2cc759c` | 60, 90 | 23.8 / 0.190 | 23.1 / 0.223 | +0.7 | [video](scenes/u12.mp4) · [frame](scenes/u12.jpg) |
| 12 | `4K/16614d69f42511ced26947d2905b36e10997488819da0ebbb6d6dfe0856700b2` | 82, 112 | 23.7 / 0.245 | 21.8 / 0.341 | +1.9 | [video](scenes/u58.mp4) · [frame](scenes/u58.jpg) |
| 13 | `7K/3941d6cd1a39010b79b9fd2d122484a43c7e555600981fcf50b61b5c4a96d9a9` | 88, 118 | 23.5 / 0.208 | 21.7 / 0.282 | +1.8 | [video](scenes/u05.mp4) · [frame](scenes/u05.jpg) |
| 14 | `2K/0bc147dbe5388bd355748a40033e41302b44f94f291fbaa1677e28187a8427e6` | 76, 106 | 23.1 / 0.206 | 23.5 / 0.242 | -0.4 | [video](scenes/u24.mp4) · [frame](scenes/u24.jpg) |
| 15 | `2K/ae223207bc314f7492e5d481b81bd5a883fdce03c436c2efbfb8618b76531c0a` | 69, 99 | 22.9 / 0.196 | 20.7 / 0.236 | +2.2 | [video](scenes/u06.mp4) · [frame](scenes/u06.jpg) |
| 16 | `4K/f7901468d19360f9c76cb6bde7e102c9e2c8fd11766a082375e494163dc2c810` | 74, 104 | 22.7 / 0.238 | 17.1 / 0.531 | +5.6 | [video](scenes/u40.mp4) · [frame](scenes/u40.jpg) |
| 17 | `5K/e009119f660d6ccf2a8e100e498fe94861e6edc6b66a0cb349878023ebf73011` | 73, 103 | 22.7 / 0.234 | 23.8 / 0.244 | -1.1 | [video](scenes/u08.mp4) · [frame](scenes/u08.jpg) |
| 18 | `8K/e88f44ffa57218b2d9f60bc6847ab2d70cd665979d54f9b9d5134ef51c6a2efe` | 65, 95 | 22.7 / 0.202 | 16.7 / 0.416 | +6.0 | [video](scenes/u10.mp4) · [frame](scenes/u10.jpg) |
| 19 | `2K/c7948434fb20f535354bdc3aa44a56a4f9cc07666509f92ac64938a8fd6069e1` | 71, 101 | 22.7 / 0.208 | 24.0 / 0.216 | -1.3 | [video](scenes/u25.mp4) · [frame](scenes/u25.jpg) |
| 20 | `3K/569f9b80122cf3b14365465017981ce3fc858dc9542e745c4be909ecb5c0f73a` | 79, 109 | 22.3 / 0.197 | 21.9 / 0.277 | +0.4 | [video](scenes/u13.mp4) · [frame](scenes/u13.jpg) |

### B. 20 held-out scenes where we beat LVSM the most (ranked by ours − LVSM)

| # | DL3DV scene | input frames | ours PSNR / LPIPS | LVSM PSNR / LPIPS | ours − LVSM (dB) | files |
|---|---|---|---|---|---|---|
| 1 | `4K/88e8c9b9d50305d4c35e9f918527b4b4c2a5f69651fe63678278aa4c0fa122c9` | 69, 99 | 16.4 / 0.322 | 7.5 / 0.687 | +8.9 | [video](scenes/u32.mp4) · [frame](scenes/u32.jpg) |
| 2 | `3K/785fc27e01679d03934ac0601acf26c54f474ccc23bb313a111f56ff6d4cbdc3` | 72, 102 | 17.1 / 0.243 | 8.5 / 0.643 | +8.7 | [video](scenes/u30.mp4) · [frame](scenes/u30.jpg) |
| 3 | `9K/4a4e103c8b176eca6f465e02506bf257869cb3e1db9caeaef1e8e5f0468058bd` | 64, 94 | 20.2 / 0.277 | 12.1 / 0.517 | +8.1 | [video](scenes/u46.mp4) · [frame](scenes/u46.jpg) |
| 4 | `3K/44c36f1b5346479d7d3df7839a9de04d3c2c915a608949bc039b79cba3a781f9` | 73, 103 | 19.8 / 0.298 | 12.9 / 0.587 | +6.9 | [video](scenes/u38.mp4) · [frame](scenes/u38.jpg) |
| 5 | `4K/5b93293a6d926ce06f6efa8dbf5429df90d14077f12456c1c48402d007fe9191` | 76, 106 | 19.0 / 0.225 | 12.2 / 0.516 | +6.8 | [video](scenes/u31.mp4) · [frame](scenes/u31.jpg) |
| 6 | `4K/e6f6f53d4c64e54e3bbfdebd6c56f82e16cbb13600dcb52b6c024eb569698314` | 76, 106 | 18.0 / 0.291 | 11.3 / 0.643 | +6.8 | [video](scenes/u51.mp4) · [frame](scenes/u51.jpg) |
| 7 | `5K/f48654f11f9546fc623f84566131e90632af7f30a78d8227cbcf4cfb0736acef` | 61, 91 | 21.1 / 0.254 | 14.8 / 0.650 | +6.2 | [video](scenes/u33.mp4) · [frame](scenes/u33.jpg) |
| 8 | `8K/e88f44ffa57218b2d9f60bc6847ab2d70cd665979d54f9b9d5134ef51c6a2efe` | 65, 95 | 22.7 / 0.202 | 16.7 / 0.416 | +6.0 | [video](scenes/u10.mp4) · [frame](scenes/u10.jpg) |
| 9 | `4K/f7901468d19360f9c76cb6bde7e102c9e2c8fd11766a082375e494163dc2c810` | 74, 104 | 22.7 / 0.238 | 17.1 / 0.531 | +5.6 | [video](scenes/u40.mp4) · [frame](scenes/u40.jpg) |
| 10 | `3K/ddb01f2d038f0dac4b7698af0ae100f9654355e0c249466b0969623fbbd471a2` | 77, 107 | 16.2 / 0.316 | 10.6 / 0.552 | +5.6 | [video](scenes/u55.mp4) · [frame](scenes/u55.jpg) |
| 11 | `10K/b425bcab90a17391437091aa57c60f750fbd882eb0d36d1476e165f9628b862a` | 82, 112 | 18.8 / 0.300 | 13.6 / 0.647 | +5.2 | [video](scenes/u34.mp4) · [frame](scenes/u34.jpg) |
| 12 | `9K/7656dde90e359fbd295e177e074ac5b73b6ae21a5d0663a8f61e1947cf8a55f8` | 86, 116 | 18.5 / 0.312 | 13.6 / 0.675 | +5.0 | [video](scenes/u39.mp4) · [frame](scenes/u39.jpg) |
| 13 | `4K/37010d1a99311404904ae13f5f94c7a77ddccfa094d893b2827c261ca9760fec` | 84, 114 | 16.2 / 0.365 | 11.4 / 0.712 | +4.8 | [video](scenes/u54.mp4) · [frame](scenes/u54.jpg) |
| 14 | `5K/641cf4e7819900400553881088a73833950042b7eebaadce7fc29a0781dcb21d` | 61, 91 | 21.7 / 0.222 | 17.0 / 0.506 | +4.7 | [video](scenes/u49.mp4) · [frame](scenes/u49.jpg) |
| 15 | `3K/0eb72bd7dfb00685ddd79805b860dd76485e8ac0903db5af2f7eeba2e85433e6` | 74, 104 | 17.8 / 0.350 | 13.4 / 0.685 | +4.5 | [video](scenes/u41.mp4) · [frame](scenes/u41.jpg) |
| 16 | `4K/8b135a73df658108e516b7c4fc43b3c4624ab554e44d7ffc58d12f8fa8ce464d` | 78, 108 | 17.7 / 0.344 | 13.3 / 0.699 | +4.4 | [video](scenes/u43.mp4) · [frame](scenes/u43.jpg) |
| 17 | `3K/729a4c2a33797c7fc5788e57aa96b5808b0d4f53f9e5050387b6cc83f12f2ff9` | 76, 106 | 17.2 / 0.338 | 13.0 / 0.611 | +4.2 | [video](scenes/u47.mp4) · [frame](scenes/u47.jpg) |
| 18 | `2K/789d1cb41c3fc57e194e9b6ce0d163ab04f16de029b53070351b8500cf0d9818` | 68, 98 | 19.2 / 0.304 | 15.2 / 0.534 | +4.1 | [video](scenes/u57.mp4) · [frame](scenes/u57.jpg) |
| 19 | `4K/41d5df0f4199ddf4f19899a45c2e08aabdd26ec88272e9d16e00236296ade792` | 84, 114 | 17.8 / 0.355 | 13.8 / 0.664 | +4.0 | [video](scenes/u36.mp4) · [frame](scenes/u36.jpg) |
| 20 | `8K/efd74a79919d75c3607f58259c38b37668b468c7b891f59393eecb4ec554ad86` | 72, 102 | 18.5 / 0.368 | 14.5 / 0.603 | +4.0 | [video](scenes/u53.mp4) · [frame](scenes/u53.jpg) |
