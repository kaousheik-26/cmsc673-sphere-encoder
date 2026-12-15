# One image → 3D object

A camera adapter (60.6M parameters) moves the SE2 latent of **one input photo** to any new camera; the frozen
SE2 decoder renders the new view, and a 3D Gaussian splat (3DGS) is fitted to the predicted views for a
3D-consistent result. Code: [`se3d/routes/r3_adapter/`](../../routes/r3_adapter/).

- **Training data:** 9,991 Objaverse objects + 728 GSO training objects (renders).
- **Test set:** 100 held-out GSO objects that never appear in training.
- **Per object:** one input photo. The adapter predicts 360 views (5 elevation rings × 72 azimuths), which are
  used to fit the 3DGS. Scores are the mean over a 120-frame 360° camera path at 25° elevation, compared with
  renders of the true mesh.
- **Rows:**
  - "direct" = the adapter's views decoded by SE2.
  - "3DGS" = a Gaussian splat fitted to the direct views and rendered at the same cameras.
  - "copy input" = the input photo used as the prediction for every view (lower bound).

## Results (100 held-out objects)

| | PSNR (dB) / SSIM / LPIPS, all 100 | PSNR / SSIM / LPIPS, best 20 |
|---|---|---|
| copy input | 14.49 / 0.768 / 0.233 | 15.18 / 0.849 / 0.150 |
| **ours, direct** | **18.83 / 0.827 / 0.157** | **21.86 / 0.909 / 0.071** |
| **ours, 3DGS of our views** | **18.99 / 0.834 / 0.162** | **22.27 / 0.916 / 0.070** |

Per-object numbers for all 100 objects: [`metrics_heldout100.json`](metrics_heldout100.json).

## Best 20 objects (lowest LPIPS of the direct views)

Video panels, left to right: input photo · true view · ours (direct) · ours (3DGS of our views). The camera
moves around the object; the PNG is one frame of the video.

| # | object | direct PSNR / LPIPS | 3DGS PSNR / LPIPS | copy input PSNR / LPIPS | files |
|---|---|---|---|---|---|
| 1 | Razer Naga MMO Gaming Mouse | 21.11 / 0.053 | 21.69 / 0.051 | 12.73 / 0.143 | [video](best20/00_Razer_Naga_MMO_Gaming_Mouse.mp4) · [frame](best20/00_Razer_Naga_MMO_Gaming_Mouse.png) |
| 2 | REEF BRAIDED CUSHION | 20.75 / 0.058 | 20.97 / 0.056 | 12.63 / 0.149 | [video](best20/01_REEF_BRAIDED_CUSHION.mp4) · [frame](best20/01_REEF_BRAIDED_CUSHION.png) |
| 3 | Cole Hardware School Bell Solid Brass 38 | 24.47 / 0.059 | 24.68 / 0.056 | 22.61 / 0.045 | [video](best20/02_Cole_Hardware_School_Bell_Solid_Brass_38.mp4) · [frame](best20/02_Cole_Hardware_School_Bell_Solid_Brass_38.png) |
| 4 | Kingston DT4000MR G2 Management Ready USB 64GB | 20.39 / 0.062 | 20.07 / 0.058 | 12.12 / 0.182 | [video](best20/03_Kingston_DT4000MR_G2_Management_Ready_USB_64GB.mp4) · [frame](best20/03_Kingston_DT4000MR_G2_Management_Ready_USB_64GB.png) |
| 5 | Womens Cloud Logo Authentic Original Boat Shoe in Black Supersoft cZR022qFI4k | 23.33 / 0.063 | 24.15 / 0.058 | 13.51 / 0.180 | [video](best20/04_Womens_Cloud_Logo_Authentic_Original_Boat_Shoe_in_Black_Supersoft_cZR022qFI4k.mp4) · [frame](best20/04_Womens_Cloud_Logo_Authentic_Original_Boat_Shoe_in_Black_Supersoft_cZR022qFI4k.png) |
| 6 | Mens Gold Cup ASV Dress Casual Venetian in Dark Brown Leather | 22.68 / 0.064 | 23.73 / 0.059 | 12.50 / 0.189 | [video](best20/05_Mens_Gold_Cup_ASV_Dress_Casual_Venetian_in_Dark_Brown_Leather.mp4) · [frame](best20/05_Mens_Gold_Cup_ASV_Dress_Casual_Venetian_in_Dark_Brown_Leather.png) |
| 7 | Diamond Visions Scissors Red | 22.09 / 0.068 | 22.77 / 0.061 | 16.44 / 0.135 | [video](best20/06_Diamond_Visions_Scissors_Red.mp4) · [frame](best20/06_Diamond_Visions_Scissors_Red.png) |
| 8 | Santa Cruz Mens G7kQXK7cIky | 23.24 / 0.069 | 24.02 / 0.065 | 13.76 / 0.184 | [video](best20/07_Santa_Cruz_Mens_G7kQXK7cIky.mp4) · [frame](best20/07_Santa_Cruz_Mens_G7kQXK7cIky.png) |
| 9 | Azure Snake Tieks Leather Snake Print Ballet Flats | 23.73 / 0.070 | 24.45 / 0.068 | 14.56 / 0.181 | [video](best20/08_Azure_Snake_Tieks_Leather_Snake_Print_Ballet_Flats.mp4) · [frame](best20/08_Azure_Snake_Tieks_Leather_Snake_Print_Ballet_Flats.png) |
| 10 | Reebok STUDIO BEAT LOW V | 22.02 / 0.071 | 22.74 / 0.068 | 11.94 / 0.194 | [video](best20/09_Reebok_STUDIO_BEAT_LOW_V.mp4) · [frame](best20/09_Reebok_STUDIO_BEAT_LOW_V.png) |
| 11 | 11pro SL TRX FG | 21.83 / 0.073 | 22.51 / 0.068 | 12.37 / 0.195 | [video](best20/10_11pro_SL_TRX_FG.mp4) · [frame](best20/10_11pro_SL_TRX_FG.png) |
| 12 | Wilton Pearlized Sugar Sprinkles 525 oz Gold | 25.77 / 0.073 | 26.43 / 0.070 | 23.66 / 0.076 | [video](best20/11_Wilton_Pearlized_Sugar_Sprinkles_525_oz_Gold.mp4) · [frame](best20/11_Wilton_Pearlized_Sugar_Sprinkles_525_oz_Gold.png) |
| 13 | Focus 8643 Lime Squeezer 10x35x188 Enamelled Aluminum Light | 20.09 / 0.076 | 20.57 / 0.071 | 16.80 / 0.133 | [video](best20/12_Focus_8643_Lime_Squeezer_10x35x188_Enamelled_Aluminum_Light.mp4) · [frame](best20/12_Focus_8643_Lime_Squeezer_10x35x188_Enamelled_Aluminum_Light.png) |
| 14 | Sea to Summit Xl Bowl | 22.82 / 0.079 | 21.75 / 0.110 | 18.24 / 0.103 | [video](best20/13_Sea_to_Summit_Xl_Bowl.mp4) · [frame](best20/13_Sea_to_Summit_Xl_Bowl.png) |
| 15 | Cole Hardware Hammer Black | 18.41 / 0.079 | 18.28 / 0.079 | 11.49 / 0.173 | [video](best20/14_Cole_Hardware_Hammer_Black.mp4) · [frame](best20/14_Cole_Hardware_Hammer_Black.png) |
| 16 | HeavyDuty Flashlight | 20.74 / 0.080 | 20.97 / 0.079 | 17.21 / 0.104 | [video](best20/15_HeavyDuty_Flashlight.mp4) · [frame](best20/15_HeavyDuty_Flashlight.png) |
| 17 | ASICS GELDirt Dog 4 SunFlameBlack | 22.99 / 0.081 | 23.53 / 0.079 | 14.39 / 0.204 | [video](best20/16_ASICS_GELDirt_Dog_4_SunFlameBlack.mp4) · [frame](best20/16_ASICS_GELDirt_Dog_4_SunFlameBlack.png) |
| 18 | In Green Company Surface Saver Ring 10 Terra Cotta | 19.94 / 0.081 | 19.49 / 0.086 | 17.93 / 0.088 | [video](best20/17_In_Green_Company_Surface_Saver_Ring_10_Terra_Cotta.mp4) · [frame](best20/17_In_Green_Company_Surface_Saver_Ring_10_Terra_Cotta.png) |
| 19 | Chefmate 8 Frypan | 18.08 / 0.082 | 18.94 / 0.074 | 12.88 / 0.147 | [video](best20/18_Chefmate_8_Frypan.mp4) · [frame](best20/18_Chefmate_8_Frypan.png) |
| 20 | Predator LZ TRX FG | 22.79 / 0.085 | 23.60 / 0.082 | 15.86 / 0.193 | [video](best20/19_Predator_LZ_TRX_FG.mp4) · [frame](best20/19_Predator_LZ_TRX_FG.png) |
