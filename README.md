<p align="center"><img src="docs/showcase/hero_2.png" width="100%" alt="Can a model tell when it is wrong? Uncertainty quantification for sweet pepper segmentation" /></p>

<p align="center">
<img src="https://img.shields.io/badge/PyTorch-U--Net_·_Mask_R--CNN_·_YOLO11-6A1B9A?style=flat&logo=pytorch&logoColor=white" />
<img src="https://img.shields.io/badge/Dataset-BUP20_sweet_peppers-8E24AA?style=flat" />
<img src="https://img.shields.io/badge/UQ-MSP_·_TS_·_TTA_·_Ensembles_·_MC_Dropout_·_EDL-AB47BC?style=flat" />
<img src="https://img.shields.io/badge/Metrics-ECE_·_Brier_·_AUROC-C2185B?style=flat" />
<img src="https://img.shields.io/badge/Compute-SLURM_GPU_cluster-E91E63?style=flat" />
</p>

<p align="center">
<b>Research project · M.Sc. Robotics · University of Bonn · 2026</b><br/>
<a href="#the-story-in-pictures">The story</a> · <a href="#semantic-segmentation-u-net">U-Net</a> · <a href="#instance-segmentation-mask-r-cnn-and-yolo11">Mask R-CNN &amp; YOLO</a> · <a href="#uncertainty-quantification-methods">UQ methods</a> · <a href="#full-results">Results</a> · <a href="#getting-started">Getting started</a>
</p>

## Why uncertainty?

A deep learning model always gives an answer: a class for every pixel, or a mask for every pepper. What it does not tell you is **how much you can trust that answer**. In agriculture this matters. A robot that monitors or harvests a greenhouse acts on these predictions, and a wrong but confident prediction means a ripe pepper is missed, an unripe one is picked, or a yield estimate is off.

So this project does not stop at training segmentation models. We train **semantic** (U-Net with a ResNet-50 encoder) and **instance** (Mask R-CNN, YOLO11) segmentation models on greenhouse images of sweet peppers, and then add **uncertainty quantification (UQ)** on top: each method gives a confidence or uncertainty for every pixel or every pepper. Finally we test whether that uncertainty can be trusted: is it well calibrated, and does it point at the places where the model is actually wrong?

<img src="docs/showcase/v2_stats.png" width="100%" alt="Key numbers" />

## The story in pictures

<img src="docs/showcase/v2_pipeline.png" width="100%" alt="Pipeline: image, semantic and instance segmentation, UQ methods, evaluation" />

### 1 · The data
<img src="docs/showcase/v2_step_data.png" width="100%" alt="BUP20 RGB image and labels" />

### 2 · First try: semantic segmentation (U-Net)
We started with semantic segmentation: a U-Net with a ResNet-50 encoder gives every pixel a class, and uncertainty is measured **per pixel**.
<img src="docs/showcase/v2_unet.png" width="100%" alt="U-Net: image, ground truth, prediction, error" />

### 3 · The problem with pixels → moving to instance segmentation
Semantic segmentation has a basic problem in a greenhouse. Peppers touch each other or hide behind leaves, and a per-pixel class map merges them into **one blob**: you cannot tell how many peppers there are, or which one is uncertain. A harvesting robot needs to reason about **each pepper**. So we moved from **pixel-level** to **instance-level** uncertainty, where every pepper gets its own mask and its own confidence.
<img src="docs/showcase/v2_step_sem_inst.png" width="100%" alt="Semantic blob vs separate instance masks" />

### 4 · Instance segmentation models
We tried three instance models on the same test set.
<img src="docs/showcase/v2_model_maskrcnn.png" width="100%" alt="Mask R-CNN" />
<img src="docs/showcase/v2_model_yolo11s.png" width="100%" alt="YOLO11s" />
<img src="docs/showcase/v2_model_yolo11m.png" width="100%" alt="YOLO11m" />
<img src="docs/showcase/v2_step_instance_models.png" width="100%" alt="Mask R-CNN vs YOLO11s vs YOLO11m" />

### 5 · Uncertainty methods
With the models in place, we added uncertainty on top. **Per pixel** on the U-Net: each method's uncertainty map next to where the model is actually wrong.
<img src="docs/showcase/v2_semantic_uq.gif" width="100%" alt="MSP, TTA, Deep Ensemble and Evidential uncertainty maps" />

**Per pepper** on Mask R-CNN: baseline vs TTA vs MC Dropout.
<img src="docs/showcase/v2_step_instance_uq.png" width="100%" alt="Instance-level baseline, TTA and MC Dropout" />

### 6 · Calibrating and evaluating the confidence
How we measure whether the uncertainty can be trusted:
<img src="docs/showcase/v2_step_eval.png" width="100%" alt="ECE, Brier, AUROC, AUPR and instance reliability diagram" />

Calibrating per pixel (U-Net, temperature scaling):
<img src="docs/showcase/v2_temp_scaling.png" width="100%" alt="Reliability diagram before and after temperature scaling" />

Calibrating per pepper (Mask R-CNN, temperature scaling and selective prediction):
<img src="docs/showcase/v2_instance_calib.png" width="100%" alt="Instance temperature scaling and selective prediction" />

### 7 · Which method wins?
<img src="docs/showcase/v2_step_compare.png" width="100%" alt="mIoU, ECE and AUROC per method" />

### 8 · Takeaways
<img src="docs/showcase/v2_step_takeaways.png" width="100%" alt="Takeaways" />

---

# Details

## Dataset

**BUP20** sweet pepper dataset from the Uni Bonn glasshouse, captured with the PathoBot robot in 2020 ([dataset page](https://agrobotics.uni-bonn.de/sweet_pepper_dataset/index.html)).

| | |
|---|---|
| Images | ~280 annotated RGB images, 1280 × 720 |
| Split | 122 train · 63 val · 93 test (eval) |
| Classes | background + 5 pepper classes: red, yellow, green, mixed red, mixed yellow |
| Labels | COCO polygons, converted to per-pixel masks (semantic) and per-pepper masks (instance) |

Peppers cover only about 2 % of each image, so every metric is reported **over all pixels** and **over foreground (pepper) pixels only**. Without the foreground view, the background makes every model look near-perfect.

## Semantic segmentation (U-Net)

- **Task:** per-pixel classification into 6 classes.
- **Model:** U-Net decoder on an ImageNet-pretrained ResNet-50 encoder (`src/model.py`).
- **Training:** cross-entropy + Dice loss, AdamW (lr 1e-4), ReduceLROnPlateau, mixed precision, early stopping, 512×512 inputs, on a GPU cluster with SLURM.

| Metric | All classes | Foreground |
|---|---|---|
| Pixel accuracy | 0.9805 | – |
| mIoU | 0.5626 | 0.4784 |
| mDice | 0.7011 | 0.6430 |

| Class | IoU | Dice |
|---|---|---|
| background | 0.9835 | 0.9917 |
| red | 0.4617 | 0.6317 |
| yellow | 0.4404 | 0.6115 |
| green | 0.6437 | 0.7832 |
| mixed_red | 0.4008 | 0.5723 |
| mixed_yellow | 0.4452 | 0.6161 |

98 % pixel accuracy looks great, but it is mostly background. On peppers only about half the area is right (mIoU ≤ 0.50) and the confidence is poorly calibrated (pepper ECE 0.23). This is exactly why uncertainty is needed.

| Training curve (foreground mIoU) | Per-class metrics |
|---|---|
| <img src="results/figures/training/miou_curve.png" width="400"> | <img src="results/figures/training/per_class_metrics.png" width="400"> |

## Instance segmentation (Mask R-CNN and YOLO11)

Instance segmentation gives every pepper its own mask and score, so uncertainty can be reported **per pepper**. All models were evaluated on the BUP20 test set (93 images) with a score threshold of 0.5; a prediction counts as correct when it has the same class and mask IoU ≥ 0.5.

**Mask R-CNN (first candidate).** A two-stage model: moderate mask quality (mAP50 0.600) and poorly calibrated scores (ECE 0.165). It is heavy and slow to train, and UQ multiplies that cost (ensembles, MC Dropout, TTA), so we moved to YOLO.

**YOLO11-seg.** Single-stage and fast, so uncertainty methods stay affordable. COCO-pretrained, trained in two sizes:

| | YOLO11s | YOLO11m |
|---|---|---|
| Input size | 1024 | 1280 |
| Epochs | 100 | 150 |
| Extra augmentation | – | rotation, flips, mixup, copy-paste |
| Speed (ms / image) | 17 | 277 |

**Model comparison**

| Metric | Mask R-CNN | YOLO11s | YOLO11m |
|---|---|---|---|
| mAP50 | 0.600 | 0.662 | **0.691** |
| mAP50-95 | 0.353 | 0.383 | **0.418** |
| Precision | 0.667 | **0.812** | 0.783 |
| Recall | 0.671 | 0.626 | **0.678** |
| F1 | 0.669 | 0.707 | **0.727** |
| ECE ↓ | 0.165 | 0.052 | **0.051** |
| Brier ↓ | 0.192 | **0.130** | 0.139 |
| AUROC ↑ | **0.836** | 0.784 | 0.795 |

Both YOLO models beat Mask R-CNN on mAP and F1 and are about 3× better calibrated. Mask R-CNN separates right from wrong predictions best (AUROC). YOLO11m is the most accurate; YOLO11s is the fastest.

Code: [`instance/maskrcnn/`](instance/maskrcnn) (detectron2) · [`instance/yolo11/`](instance/yolo11) (Ultralytics) · metrics script and CSVs in [`instance/yolo11/results/`](instance/yolo11/results)

<details>
<summary><b>YOLO11s per-class results and instance-level calibration</b></summary>

| Class | Precision | Recall | Mask mAP50 | Mask mAP50-95 |
|---|---|---|---|---|
| red | 0.468 | 0.660 | 0.593 | 0.340 |
| yellow | 0.583 | 0.657 | 0.600 | 0.277 |
| green | 0.707 | 0.716 | 0.729 | 0.407 |
| mixed_red | 0.800 | 0.628 | 0.731 | 0.480 |
| mixed_yellow | 0.740 | 0.524 | 0.659 | 0.410 |
| **all (mask)** | 0.660 | 0.637 | 0.662 | 0.383 |

Instance-level calibration over all 2,138 predicted peppers (confidence ≥ 0.25): 1,400 correct, 738 wrong (656 with no pepper there, 82 with the wrong class), 478 of 1,960 real peppers missed. Instance accuracy 0.655, mean confidence 0.658, **ECE 0.064**, Brier 0.152, **AUROC 0.848**, AUPR (errors) 0.717. Correct peppers get a mean confidence of 0.751, wrong ones 0.481.

| Class | Predictions | Accuracy | Mean confidence | ECE |
|---|---|---|---|---|
| red | 143 | 0.503 | 0.634 | 0.144 |
| yellow | 215 | 0.563 | 0.644 | 0.101 |
| green | 1,596 | 0.680 | 0.656 | 0.071 |
| mixed_red | 60 | 0.700 | 0.738 | 0.146 |
| mixed_yellow | 124 | 0.637 | 0.686 | 0.121 |

</details>

## Uncertainty quantification methods

Every method is evaluated with the same metrics (see [Evaluation metrics](#evaluation-metrics)). Methods 1–6 run per pixel on the semantic U-Net (93 test images); method 7 is per pepper on Mask R-CNN.

### 1. Maximum Softmax Probability (MSP)
Uncertainty = 1 − max softmax probability, from one normal forward pass. No extra training or passes: this is the baseline every other method should beat. MSP lights up almost only along pepper boundaries, which is where the model makes its mistakes.

| Category | Metric | All pixels | Foreground |
|---|---|---|---|
| Calibration | ECE ↓ | 0.0102 | 0.2269 |
| | Brier ↓ | 0.0326 | 0.5144 |
| Error detection | AUROC ↑ | 0.8961 | 0.6471 |
| | AUPR ↑ | 0.3150 | 0.4305 |

<img src="results/figures/msp/msp_1600938543151239.png" width="800">

`src/msp_uq.py` · [metrics](results/metrics/msp_uq_metrics.json)

### 2. Temperature Scaling
Post-hoc calibration: the logits are divided by one scalar **T**, fitted by minimising NLL with LBFGS on 1.26 M validation pixels. **T = 1.391**, validation NLL 0.118 → 0.106. Predictions do not change; only the confidence is rescaled.

| Metric | Before | After |
|---|---|---|
| ECE (foreground) | 0.2269 | **0.1929** |
| Brier (foreground) | 0.5144 | **0.4869** |
| ECE (all pixels) | 0.0102 | 0.0120 |
| Brier (all pixels) | 0.0326 | **0.0316** |

<img src="results/figures/temperature_scaling/reliability_diagram.png" width="650">

`src/temperature_scaling.py` · [metrics](results/metrics/temperature_scaling_metrics.json)

### 3. Test-Time Augmentation (TTA)
Each image is predicted under 8 views (flips, rotations), the predictions are mapped back and averaged. Uncertainty = predictive entropy and disagreement between views. No retraining needed.

| Metric | Value |
|---|---|
| Pixel accuracy | 0.9815 |
| mIoU / mDice (foreground) | 0.4907 / 0.6536 |
| ECE (foreground / all) | 0.1794 / 0.0062 |
| Brier (foreground / all) | 0.4887 / 0.0290 |
| Entropy AUROC (foreground / all) | 0.656 / **0.954** |
| Disagreement AUROC (foreground / all) | 0.602 / 0.808 |
| Mean entropy: correct vs wrong pixels | 0.024 vs 0.283 (**12×**) |

<img src="results/figures/tta/tta_1600938543151239.png" width="800">

`src/tta.py`, `src/tta_uq_eval.py` · [metrics](results/metrics/tta_uq_metrics.json)

### 4. Deep Ensembles
5 U-Nets trained independently with different seeds (42–46), averaged at test time. Uncertainty = predictive entropy, mutual information (the epistemic part) and member disagreement.

| Metric | Value |
|---|---|
| Pixel accuracy | **0.9841** |
| mIoU / mDice (foreground) | **0.5402 / 0.6956** |
| ECE (foreground / all) | **0.1624** / 0.0060 |
| Brier (foreground / all) | 0.4110 / 0.0250 |
| Entropy AUROC (foreground / all) | 0.733 / 0.943 |
| Mutual-information AUROC (foreground / all) | 0.697 / 0.957 |
| Disagreement AUROC (foreground / all) | 0.634 / 0.740 |

<img src="results/figures/deep_ensemble/ensemble_1600938543151239.png" width="800">

`src/ensemble_train.py`, `src/deep_ensemble_eval.py` · [metrics](results/metrics/deep_ensemble_metrics.json)

### 5. MC Dropout
Dropout is kept switched on at test time and the image is passed through the network several times; every pass drops different neurons, so the predictions differ. The average is the prediction, and the spread (predictive entropy, mutual information) is the uncertainty. It approximates a Bayesian network without training several models.

| Metric (semantic U-Net, foreground) | Value |
|---|---|
| Pixel accuracy | 0.9806 |
| mIoU / mDice | 0.4734 / 0.6410 |
| ECE ↓ | 0.1692 |

*These numbers are from the final presentation; the full metrics file is not stored in this repository.*

MC Dropout was also applied to the **instance** model, where each pepper's mask and score vary between passes:

<img src="docs/showcase/v2_step_instance_uq.png" width="800">

`src/mc_dropout.py` (semantic) · [`instance/uq/uq_methods/mc_dropout.py`](instance/uq/uq_methods/mc_dropout.py) (instance)

### 6. Evidential Deep Learning
The network outputs **evidence** for a Dirichlet distribution instead of softmax probabilities. It is trained with an evidential loss plus a KL regulariser towards the uniform Dirichlet, so it can say "I don't know" in a single forward pass. Uncertainty = K / Σα.

| Metric | Value |
|---|---|
| Pixel accuracy | 0.9815 |
| mIoU / mDice (foreground) | 0.4808 / 0.6415 |
| ECE (foreground / all) | 0.1787 / 0.3051 |
| Brier (foreground / all) | **0.3746** / 0.1437 |
| Evidential AUROC (foreground / all) | **0.885** / 0.377 |
| Predictive-entropy AUROC (foreground / all) | 0.828 / 0.674 |

It is the best detector of wrong pepper pixels, but it stays uncertain on easy background, so its all-pixel calibration is poor.

<img src="results/figures/evidential/evidential_1600938543151239.png" width="800">

`src/evidential_train.py`, `src/evidential_eval.py` · [metrics](results/metrics/evidential_metrics.json)

### 7. Instance-level uncertainty (Mask R-CNN)
The same ideas applied **per pepper** on the Mask R-CNN (ResNet-50 FPN, detectron2), over 2,632 predicted peppers on the test set (all scores, no threshold):

| Method | Result |
|---|---|
| Temperature scaling | T = 1.71 · ECE **0.191 → 0.157** · mean confidence 0.723 → 0.676 (accuracy 0.532) |
| Selective prediction | Keep the most confident peppers only: 10 % → **96.6 %** correct, 25 % → 94.8 %, 50 % → 82.7 %, all → 53.2 % · AURC 0.200 |
| TTA, MC Dropout | Several passes per image; each pepper's mask and score vary between passes (see figure above) |

<img src="docs/showcase/v2_instance_calib.png" width="800">

Code: [`instance/uq/uq_methods/`](instance/uq/uq_methods) (`temperature_scaling.py`, `selective_prediction.py`, `tta.py`, `mc_dropout.py`) · results: [`instance/uq/output/`](instance/uq/output)

## Evaluation metrics

All implemented from scratch and reported over all pixels and over foreground pixels.

| Metric | Question it answers | Better |
|---|---|---|
| **ECE** (Expected Calibration Error, 15 bins) | When the model says 80 % sure, is it right 80 % of the time? | lower |
| **Brier score** | How far is the confidence from the true answer (0/1)? | lower |
| **Reliability diagram** | Accuracy vs confidence per bin; perfect calibration is the diagonal | closer to diagonal |
| **AUROC** | Does the uncertainty separate wrong predictions from right ones? (0.5 = guessing) | higher |
| **AUPR** | Same, focused on finding the errors | higher |
| **mIoU / mDice / mAP** | Segmentation quality | higher |

## Full results

**Semantic segmentation (U-Net, 93 test images)**

| Method | Pixel acc. | Foreground mIoU | Foreground ECE ↓ | Foreground Brier ↓ | AUROC (fg) ↑ | AUROC (all) ↑ |
|---|---|---|---|---|---|---|
| Baseline + **MSP** | 0.9805 | 0.478 | 0.227 | 0.514 | 0.647 | 0.896 |
| **Temperature Scaling** (T = 1.39) | 0.9805 | 0.478 | 0.193 | 0.487 | – | – |
| **Test-Time Augmentation** (8 views) | 0.9815 | 0.491 | 0.179 | 0.489 | 0.656 | **0.954** |
| **Deep Ensemble** (5 members) | **0.9841** | **0.540** | **0.162** | 0.411 | 0.733 | 0.943 |
| **MC Dropout*** | 0.9806 | 0.473 | 0.169 | – | – | – |
| **Evidential Deep Learning** | 0.9815 | 0.481 | 0.179 | **0.375** | **0.885** | 0.377 |

*From the final presentation. Foreground = pepper pixels only. AUROC treats each method's uncertainty map as a detector of misclassified pixels.*

**Instance segmentation (93 test images, score ≥ 0.5):** see the [model comparison](#instance-segmentation-mask-r-cnn-and-yolo11). **Instance-level uncertainty (Mask R-CNN):** temperature scaling ECE 0.191 → 0.157; selective prediction 96.6 % accuracy at 10 % coverage.

**Takeaways: uncertainty methods (semantic U-Net)**
- **Deep Ensembles** gave the best semantic results: **+6.2 points foreground mIoU** (0.478 → 0.540) and the lowest foreground calibration error, at 5× training and inference cost.
- **Evidential Deep Learning** gave the best uncertainty on peppers (**foreground AUROC 0.885**, best Brier) from a single forward pass, but poor all-pixel calibration.
- **TTA** needs no retraining and was the best detector of errors over the whole image (**AUROC 0.954**).
- **Temperature Scaling** is the cheapest fix: one scalar cut foreground ECE by **15 %** without changing a single prediction.
- Across all methods, uncertainty concentrates on **pepper boundaries and occluded peppers**, which is where the errors are.

**Takeaways: uncertainty methods (per pepper, Mask R-CNN)**
- **Temperature scaling** (T = 1.71) cuts instance ECE from 0.191 to 0.157.
- **Selective prediction:** keeping only the 10 % most confident peppers gives 96.6 % accuracy vs 53.2 % overall, so the confidence ranks peppers well.

**Takeaways: segmentation models (instance level)**
- **YOLO11m** is the most accurate instance model (mAP50 0.691, F1 0.727); **YOLO11s** is 16× faster with similar calibration.
- Both YOLO models are about **3× better calibrated** than Mask R-CNN (ECE ~0.05 vs 0.165).

## Next steps

- **BUP-ST20:** the larger instance-level dataset from the same glasshouse (16,240 RGB images, 275 annotated sequences, 3,810 manually annotated evaluation frames) for instance UQ and out-of-distribution tests.
- **Laplace approximation** on the trained YOLO: a post-hoc Bayesian method (no retraining) that samples model versions from the weight posterior; the spread gives per-pepper epistemic uncertainty.
- **Meta-classification** (Maag et al.): per-pepper features (score, mask entropy, size, occlusion) and gradient boosting to predict whether each mask is correct, and to recover missed peppers.
- **Learned aleatoric uncertainty** (Kendall & Gal): an extra variance output in the YOLO mask head.

## Repository structure

```
Uncertainty_Quantification/
├── src/
│   ├── config.py               # paths, hyperparameters, classes (env-var overridable)
│   ├── convert_masks.py        # COCO polygons → per-pixel PNG label masks
│   ├── dataset.py              # PyTorch Dataset + albumentations transforms
│   ├── model.py                # U-Net with ResNet-50 encoder
│   ├── train.py                # training loop (CE + Dice, AMP, early stopping)
│   ├── evaluate.py             # IoU / Dice / pixel accuracy
│   ├── visualize.py            # training curves + metric plots
│   ├── msp_uq.py               # UQ 1: max softmax probability
│   ├── temperature_scaling.py  # UQ 2: temperature scaling
│   ├── tta.py, tta_uq_eval.py  # UQ 3: test-time augmentation
│   ├── ensemble_train.py       # UQ 4: train one ensemble member
│   ├── deep_ensemble_eval.py   #       evaluate the 5-member ensemble
│   ├── evidential_train.py     # UQ 5: evidential loss + training
│   ├── evidential_eval.py      #       evidential uncertainty evaluation
│   └── mc_dropout.py           # UQ: MC Dropout + shared ECE / Brier / AUROC helpers
├── scripts/slurm/              # SLURM batch jobs for every step
├── instance/                   # instance segmentation (per pepper)
│   ├── maskrcnn/               # Mask R-CNN (detectron2): train, evaluate, visualise, SLURM
│   ├── yolo11/                 # YOLO11-seg (Ultralytics): COCO→YOLO, train, evaluate, SLURM
│   │   └── results/            # metrics script, notebook, per-class and calibration CSVs
│   └── uq/                     # per-pepper UQ on Mask R-CNN
│       ├── uq_methods/         # temperature scaling, selective prediction, TTA, MC Dropout, calibration
│       └── output/             # temperature-scaling and selective-prediction results
├── results/
│   ├── metrics/                # JSON + text reports for every method
│   ├── training_history/       # per-epoch loss / accuracy / mIoU
│   └── figures/                # training curves, reliability diagram, example panels per method
├── docs/                       # presentation (.pptx), slide images, result tables (.xlsx), showcase/ (README panels)
├── requirements.txt
└── README.md
```

## Getting started

### 1. Install
```bash
git clone https://github.com/S-SAMRINA/Uncertainty_Quantification.git
cd Uncertainty_Quantification
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

### 2. Data
Download BUP20 from the [Uni Bonn AgRobotics page](https://agrobotics.uni-bonn.de/sweet_pepper_dataset/index.html) and arrange it as:
```
data/
├── annotations_train.json
├── annotations_val.json
├── annotations_eval.json
└── images/<file_name from the JSON>
```
Or point to an existing copy: `export BUP20_DATA_DIR=/path/to/data`.

### 3. Run
```bash
# Base model
python src/convert_masks.py                 # label masks        → masks/
python src/train.py                         # train U-Net        → output/checkpoints/best_model.pth
python src/evaluate.py                      # baseline metrics   → output/metrics/

# Uncertainty methods
python src/msp_uq.py                        # MSP                → output/msp_uq/
python src/temperature_scaling.py           # Temperature scaling→ output/temperature_scaling/
python src/tta.py && python src/tta_uq_eval.py                       # TTA → output/tta/
for i in 1 2 3 4 5; do python src/ensemble_train.py --member $i --seed $((41+i)); done
python src/deep_ensemble_eval.py            # Deep Ensemble      → output/deep_ensemble/
python src/evidential_train.py && python src/evidential_eval.py      # EDL → output/evidential/
```
On a SLURM cluster, submit the matching script from the repo root: `sbatch scripts/slurm/<name>_job.sh`.

**Instance segmentation and per-pepper UQ**
```bash
# YOLO11-seg (see instance/yolo11/README.md)
cd instance/yolo11
python scripts/coco_to_yolo.py --dataset <name>          # COCO JSON → YOLO labels
DATASET=<name> sbatch slurm/train.slurm                  # yolo11s-seg
DATASET=<name> MODEL=yolo11m-seg.pt sbatch slurm/train.slurm

# Mask R-CNN (see instance/maskrcnn/README.md)
cd instance/maskrcnn && sbatch slurm/train.slurm

# Per-pepper UQ on Mask R-CNN (run from instance/uq/)
cd instance/uq && export PYTHONPATH=.
python uq_methods/extract_instance_confidence.py         # score + match per pepper → output/instance_calibration_data.json
D=output/instance_calibration_data.json
python uq_methods/temperature_scaling.py  --data $D --out output/temperature_scaling_results.json --plot output/temperature_scaling_reliability.png
python uq_methods/selective_prediction.py --data $D --out output/selective_prediction_results.json --plot output/selective_prediction_curve.png
python uq_methods/tta.py && python uq_methods/mc_dropout.py
```

Model weights (`*.pth`, ~180 MB each) are not stored in the repo.

## Team

| Role | Name |
|---|---|
| Team | **Samrina Sheriff**, Pratik Luitel, Zwanish, Sukruta, Lohit |
| Supervisor | Mohammed Farag |

**My part (Samrina):** segmentation masks and U-Net (ResNet) for semantic segmentation; Mask R-CNN and YOLO for instance segmentation; UQ methods: softmax (MSP), temperature scaling, TTA, Laplace approximation, deep ensembles, MC dropout.

University of Bonn, M.Sc. Robotics · Dataset: BUP20, Agricultural Robotics & Engineering, University of Bonn.

## References
- Ronneberger et al., *U-Net: Convolutional Networks for Biomedical Image Segmentation*, MICCAI 2015.
- Hendrycks & Gimpel, *A Baseline for Detecting Misclassified and Out-of-Distribution Examples*, ICLR 2017.
- Guo et al., *On Calibration of Modern Neural Networks*, ICML 2017.
- Wang et al., *Aleatoric Uncertainty Estimation with Test-Time Augmentation for Medical Image Segmentation*, Neurocomputing 2019.
- Lakshminarayanan et al., *Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles*, NeurIPS 2017.
- Sensoy et al., *Evidential Deep Learning to Quantify Classification Uncertainty*, NeurIPS 2018.
- Gal & Ghahramani, *Dropout as a Bayesian Approximation: Representing Model Uncertainty in Deep Learning*, ICML 2016.
- He et al., *Mask R-CNN*, ICCV 2017.
- Jocher et al., *Ultralytics YOLO11*, 2024.
- Geifman & El-Yaniv, *Selective Classification for Deep Neural Networks*, NeurIPS 2017.
- Kendall & Gal, *What Uncertainties Do We Need in Bayesian Deep Learning for Computer Vision?*, NeurIPS 2017.
- Maag et al., *Time-Dynamic Estimates of the Reliability of Deep Semantic Segmentation Networks* / meta-classification for instance segmentation, 2021.
