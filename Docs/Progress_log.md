# This is the progress log for Stripe Meets Window: Merging Stripe and Windowed Mamba Scans with Learned Routing for Local and Global Context in Remote Sensing Super-Resolution

# Log:
## 4/11/2026:
1. Downloaded mamba on wsl and installed it, and downloaded EAMamba and installed it as well. Setup the environment as well. Downloaded MambaIR as a reference as well.
2. Downloaded a dummy dataset cifar, and tried to train and infer EAMamba on it to make sure everything is in order
3. Downloaded AIDs dataset and LoveDA-Val and inspected them
4. Read several similar paper (literature Review)
    - [MambaIR: A Simple Baseline for Image Restoration with State-Space Model](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/02740.pdf). ECCV 2024.
    - Lin et al. [EAMamba: Efficient All-Around Vision State Space Model for Image Restoration](https://openaccess.thecvf.com/content/ICCV2025/papers/Lin_EAMamba_Efficient_All-Around_Vision_State_Space_Model_for_Image_Restoration_ICCV_2025_paper.pdf). ICCV 2025.
    - Y.-K. Hsieh et al. [Partial Ring Scan: Revisiting Scan Order in Vision State Space Models](https://arxiv.org/abs/2602.04170). ICML 2026.
    - S. Chen, L. Zhang, L. Zhang. [HSRMamba: Contextual Spatial-Spectral State Space Model for Single Hyperspectral Image Super-Resolution](https://arxiv.org/abs/2501.18500). IJCAI 2025 (arXiv:2501.18500).

## 10/11/2026:
1. Moved to a new laptop (RTX 4050, 6 GB), rebuilt the environment, and downloaded the official MaIR code as the baseline.
2. Made a fixed split of the AID dataset (aerial images, 30 scene classes such as airport, forest, parking; 600x600 pixels). Each HR image is shrunk 4x with bicubic interpolation to 150x150 (LR); the model learns LR -> HR. Images are drawn per class, so every split has all 30 classes, and the split is fixed (seed 0) so every run uses the same images:

| Split | Images | Per class | Used for |
|---|---|---|---|
| Train | 3,000 | 100 | training (random 256x256 HR crops) |
| Val | 60 | 2 | checked every 1,500 iterations during training to pick the best checkpoint |
| Test | 900 | 30 | scored once at the end; the final reported number |

   Val is small (60 images), so its PSNR is lower than test's (it happens to contain harder images) and noisier. Compare runs only on the same split.

## 11/11/2026:
1. Trained the MaIR baseline (E0, 75k iterations, batch 4, seed 10) and evaluated it on the **AID test set (900 images)**, x4, PSNR/SSIM on the Y (brightness) channel:

| Method | PSNR (dB) | SSIM |
|---|---|---|
| Bicubic | 28.71 | 0.7313 |
| MaIR-S (E0) | **30.64** | **0.8030** |

2. Wrote the window branch: 8x8 windows, 4 centre-out spirals + their reverses, Swin-style shifted windows.

## 12/11/2026:
1. Trained the window branch only (E-W, no stripe branch, batch 2, 75k iterations, seed 10).

## 13/11/2026:
1. Trained stripe + window branch fused by a plain sum (E1, batch 2, 75k iterations, seed 10). Results on the **AID val set (60 images)**, best checkpoint, x4, Y channel. E-W and E1 are not scored on the test set yet, so all three runs are compared on val here (E0's 30.32 on val is the same model as its 30.64 on test):

| Run | Branches | Batch | Params | PSNR (dB) | SSIM |
|---|---|---|---|---|---|
| E0 | stripe only (MaIR) | 4 | 1.37 M | **30.32** | **0.8013** |
| E-W | window only | 2 | 1.95 M | 30.25 | 0.7990 |
| E1 | stripe + window (sum) | 2 | 2.45 M | 30.27 | 0.7998 |

2. E1 is only +0.02 dB over E-W (within noise). Not yet a clean comparison with E0 (batch 2 = half the training crops); next: MaIR at batch 2 as the control.

## 18/11/2026:
1. Scored E-W and E1 on the **AID test set (900 images)**, x4, Y channel, seed 10:

| Run | Branches | Batch | Params | PSNR (dB) | SSIM |
|---|---|---|---|---|---|
| Bicubic | - | - | - | 28.71 | 0.7313 |
| E0 | stripe only (MaIR) | 4 | 1.37 M | **30.64** | **0.8030** |
| E-W | window only | 2 | 1.95 M | 30.57 | 0.8007 |
| E1 | stripe + window (sum) | 2 | 2.45 M | 30.59 | 0.8013 |

2. Trained MaIR at batch 2 (E0-b2), the fair control for E-W and E1. Results on the **AID val set (60 images)**, all at batch 2:

| Run | Branches | Params | s/iter | PSNR (dB) | SSIM |
|---|---|---|---|---|---|
| E0-b2 | stripe only (MaIR) | 1.37 M | 0.21 | **30.28** | **0.8000** |
| E-W | window only | 1.95 M | 0.66 | 30.25 | 0.7990 |
| E1 | stripe + window (sum) | 2.45 M | 0.81 | 30.27 | 0.7998 |

3. At the same batch, the window branch does not beat MaIR yet (differences of 0.005-0.03 dB, within noise). Most of E0's earlier lead came from the bigger batch.
4. Wrote the learned router (per-window weights for the two branches); not trained yet.

## 23/11/2026:
1. Scored MaIR at batch 2 (E0-b2) on the **AID test set (900 images)**: 30.60 dB / 0.8015. Then compared the models image by image on the same 900 test images (mean PSNR difference B - A, and how often B is better):

| B vs A | Mean difference (dB) | B better on |
|---|---|---|
| E1 (stripe + window) vs E0-b2 (MaIR, batch 2) | -0.011 | 41% of images |
| E-W (window only) vs E0-b2 (MaIR, batch 2) | -0.030 | 20% of images |
| E1 (stripe + window) vs E-W (window only) | +0.019 | 76% of images |
| E0-b2 (MaIR, batch 2) vs E0 (MaIR, batch 4) | -0.043 | 11% of images |

   All differences are below about 0.05 dB, the noise level of one training seed. The window models lose most on parking lots (E-W -0.145 dB, E1 -0.050 dB).
2. Started training the router (E2: stripe + window, weighted per window by a learned softmax, batch 2, 75k iterations, seed 10). The run stopped at iteration 25,000 when WSL restarted (Windows sleep/update) and was resumed from iteration 22,500.

## 25/11/2026:
1. Router run E2 finished. Results on the **AID test set (900 images)**, x4, Y channel, seed 10, all at batch 2:

| Run | Branches | Params | PSNR (dB) | SSIM |
|---|---|---|---|---|
| E0-b2 | stripe only (MaIR) | 1.37 M | **30.60** | **0.8015** |
| E1 | stripe + window (sum) | 2.45 M | 30.59 | 0.8013 |
| E2 | stripe + window (learned router) | 2.46 M | 30.59 | 0.8013 |

2. The router gives no gain over the plain sum (E2 - E1 = -0.001 dB). It learned to prefer the stripe branch (mean stripe weight 0.72), but the weight is mostly fixed per block and hardly changes from window to window.
3. Reviewed the code for ways to improve the results and wrote a ranked list of 21 ideas (`improvements.md`), for example: start from MaIR's pretrained weights, alternate stripe and window blocks, fit batch 4 for the window models, fix the border wrap-around of the shifted windows.

## 26/11/2026:
1. Trained alternating blocks (E3): instead of both scans in every block, the 24 blocks take turns (stripe-only, window-only, ...), so the model has exactly MaIR's 1.37 M parameters. Batch 2, 75k iterations, seed 10. Results on the **AID val set (60 images)**:

| Run | Branches | Params | s/iter | PSNR (dB) | SSIM |
|---|---|---|---|---|---|
| E0-b2 | stripe only (MaIR) | 1.37 M | 0.21 | **30.28** | **0.8000** |
| E1 | stripe + window (sum) | 2.45 M | 0.81 | 30.27 | 0.7998 |
| E3 | alternating stripe / window blocks | 1.37 M | 0.24 | 30.27 | 0.7997 |

   E3 matches E1 with 44% fewer parameters and about 3x the speed, but it still does not beat MaIR. Not scored on test yet.
2. Pretrained start (E4): downloaded the MaIR authors' weights trained on DIV2K (a large set of ordinary photos) and fine-tuned them on AID with the same recipe as E0 (batch 4, 75k iterations, seed 10). Results on the **AID test set (900 images)**:

| Run | Start | PSNR (dB) | SSIM |
|---|---|---|---|
| Bicubic | - | 28.71 | 0.7313 |
| E0 | random weights, trained on AID | 30.64 | 0.8030 |
| E4-0 | DIV2K weights, no AID training | 30.64 | 0.8038 |
| E4 | DIV2K weights, then trained on AID | **30.89** | **0.8104** |

3. E4 is +0.25 dB over E0 and better on 99% of the test images, in all 30 classes (most on parking lots, +0.66 dB). This is our best model so far. It is a training-recipe gain, not a window-branch result: our runs see only 2-4% of the training crops of MaIR's original recipe, and the pretrained weights make up for that.

## 27/11/2026:
1. Cross-dataset test on **LoveDA** (models trained on AID only, never on LoveDA): 800 tiles of 512x512 from LoveDA Val (400 urban, 400 rural), shrunk 4x with the same bicubic operator, x4, Y channel, seed 10:

| Run | Branches / start | PSNR all (dB) | Urban | Rural |
|---|---|---|---|---|
| Bicubic | - | 33.09 | 30.58 | 35.60 |
| E0 | MaIR, batch 4 | 35.56 | 32.66 | 38.46 |
| E0-b2 | MaIR, batch 2 | 35.51 | 32.63 | 38.40 |
| E-W | window only | 35.41 | 32.57 | 38.24 |
| E1 | stripe + window (sum) | 35.46 | 32.61 | 38.32 |
| E2 | stripe + window (router) | 35.48 | 32.60 | 38.36 |
| E3 | alternating blocks | 35.51 | 32.61 | 38.40 |
| E4-0 | DIV2K weights, no AID training | 35.69 | 32.87 | 38.51 |
| E4 | DIV2K weights + AID | **35.81** | **32.96** | **38.67** |

2. The AID ranking holds on LoveDA: E4 is again +0.25 dB over E0, and the window models stay slightly below MaIR (a bit more than on AID, mostly on rural tiles). The router weights hardly change with the land type (less than 0.02 on average); only one block leans more toward the window branch on roads (stripe weight 0.59) than on forest (0.79).
3. Prepared E5: the alternating-block window model (E3) started from the same DIV2K weights as E4 (each window block starts from its block's pretrained stripe weights), batch 4. Not trained yet; it will be compared with E4.
4. Made the progress slides (problem, baseline, code, the first two experiments, published AID results, future experiments).

## 3/12/2026:
1. Scored the alternating-block model (E3) on the **AID test set (900 images)**: 30.59 dB / 0.8014, the same as MaIR at batch 2 (30.60 dB / 0.8015).
2. Trained the alternating-block window model from the DIV2K weights (E5: E3's network, each window block starting from its block's pretrained stripe weights, batch 4, 75k iterations, seed 10, 11 h 44 min). Results on the **AID test set (900 images)**, x4, Y channel:

| Run | Model | Start | PSNR (dB) | SSIM |
|---|---|---|---|---|
| E3 | alternating stripe / window blocks | random, batch 2 | 30.59 | 0.8014 |
| E4 | MaIR (stripe only) | DIV2K weights | **30.89** | **0.8104** |
| E5 | alternating stripe / window blocks | DIV2K weights | 30.87 | 0.8098 |

3. The pretrained start helps the window model as much as MaIR (E5 is +0.28 dB over E3), but the window model still does not beat MaIR: E5 - E4 = -0.017 dB, better on only 31% of the images, below the noise of one seed. Before any AID training the converted window model started 0.15 dB behind; training closed most of that gap.

## 10/12/2026:
1. Test-time self-ensemble on our best model (E4): the model runs on 8 flipped / rotated copies of each test image, each output is turned back, and the 8 are averaged. No training needed. Results on the **AID test set (900 images)**:

| Run | PSNR (dB) | SSIM | Time per image |
|---|---|---|---|
| E4 | 30.89 | 0.8104 | 0.33 s |
| E4 + self-ensemble x8 | **30.94** | **0.8115** | 2.5 s |

   +0.055 dB, better on 98.7% of the images, most on parking lots (+0.12 dB).
2. **Decision: the window branch is dropped.** Five window variants (window only, stripe + window, router, alternating blocks, alternating blocks from pretrained weights) all ended within 0.03 dB of MaIR, while every change that gave the model more training signal helped clearly (pretrained start +0.25 dB, batch 4 instead of 2 +0.04 dB, self-ensemble +0.055 dB). New goal: raise the AID x4 number above the published models (FreMamba 31.07, RGT 30.91, as reported on their own split). Searched the literature for ideas and listed them in `improvements.md` (bigger pretrained model, a test-time fix for MaIR's global pooling, distillation from a big model, wavelet loss, more training images, scene-conditioned SR, per-image test-time adaptation).
3. Scored the **full MaIR** (the authors' classic-SR x4 model, 19.6 M parameters, 14x our MaIR-S, trained on DF2K) on AID **without any AID training** (E6-0). **AID test set (900 images)**:

| Run | Params | AID training | PSNR (dB) | SSIM |
|---|---|---|---|---|
| E4 | 1.37 M | yes | 30.89 | 0.8104 |
| E4 + self-ensemble x8 | 1.37 M | yes | 30.94 | 0.8115 |
| E6-0 full MaIR | 19.6 M | **no** | **30.95** | **0.8119** |

   E6-0 is +0.063 dB over E4 (better on 78% of the images) without seeing AID. It loses only on parking lots (-0.16 dB) and residential areas, the classes where AID training helped the small model most.
4. The full MaIR did not fit in 6 GB for training. Wrote gradient checkpointing (each block keeps only its input and recomputes its inside during the backward pass; MaIR's own switch for this is broken). It gives exactly the same outputs and gradients as MaIR. Training memory on the 6 GB GPU (64x64 crops, with Adam):

| Batch | Before | With checkpointing |
|---|---|---|
| 1 | 5.3 GB (too big) | 0.5 GB, 1.2 s/step |
| 2 | 10.7 GB (spills into RAM, 55 s/step) | 0.8 GB, 2.5 s/step |
| 4 | out of memory | 1.4 GB, 4.6 s/step |

5. Started fine-tuning the full MaIR on AID (E6): batch 4, 12,000 iterations (16 epochs; 75k would take ~96 h at 4.6 s/step), learning rate 1e-4 halved at 50/80/90/95% of training, seed 10.

## 11/12/2026:
1. E6 finished (12,000 iterations, 13 h 38 min). Results on the **AID val set (60 images)**, x4, Y channel, seed 10:

| Run | Model | PSNR (dB) | SSIM |
|---|---|---|---|
| E4 | MaIR-S, DIV2K start + AID | 30.56 | 0.8092 |
| E6-0 | full MaIR, no AID training | 30.64 | 0.8110 |
| E6 | full MaIR + AID fine-tuning | **30.74** | **0.8146** |

2. AID fine-tuning adds +0.10 dB on val over the full model's starting point, and the val score was still rising at the end (30.67 at 1,500 iterations -> 30.74 at 12,000), so a longer run would likely help. Not scored on the test set yet.
