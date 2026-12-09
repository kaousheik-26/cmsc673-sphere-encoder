# Results

Every number here is measured on test data that the models never saw in training. Each folder has a README
with the tables, the exact test set and protocol, per-item metrics as JSON, and images / videos.

| Task | Folder | Test set | Headline | What is inside |
|---|---|---|---|---|
| One image → 3D object | [`one_image_to_3d/`](one_image_to_3d/) | 100 held-out GSO objects | PSNR 18.83 dB / LPIPS 0.157 (copy input: 14.49 / 0.233) | best 20 objects: 360° videos (input · true · ours · ours 3DGS); metrics of all 100 |
| Scene from 2 posed views | [`scene_two_views/`](scene_two_views/) | 250 held-out DL3DV scenes | PSNR 18.45 dB / LPIPS 0.319 (LVSM: 16.98 / 0.450) | new camera paths for 8 scenes; per-scene videos vs LVSM (best 20, biggest wins 20); metrics of all 250 |
| Text → multi-view 3D object | [`text_to_3d/`](text_to_3d/) | 2,000 held-out captions | text match 38.0%, KID 0.09, 3DGS held-out LPIPS 0.202 (real: 65.0%, 0.00, 0.127) | best 20 of 2,000: 12 views + 3DGS orbit video; decoder comparison |
| Early route 1: warp-and-fill | [`warp_r1/`](warp_r1/) | 5 GSO objects, 3 CO3D sequences | 17.52 dB / 0.243 | figures and metrics, see [`../docs/early_routes_r1_r2.md`](../docs/early_routes_r1_r2.md) |
| Early route 2: latent search | [`latent_search/`](latent_search/) | 30 to 10,000 objects | see the doc | figures and metrics, see [`../docs/early_routes_r1_r2.md`](../docs/early_routes_r1_r2.md) |

Abbreviations:

- **PSNR:** in dB; higher is better.
- **LPIPS:** LPIPS-vgg; lower is better.
- **3DGS:** a 3D Gaussian splat fitted to the predicted views.
- **3DGS held-out LPIPS:** fit the splat on 8 of the 12 generated views, render the other 4, compare; lower
  means more 3D-consistent views.
- **KID:** Kernel Inception Distance on DINOv3 features vs real objects; lower is more realistic.
