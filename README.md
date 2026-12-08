# Reducing False Positives and False Negatives in Medical Image Classification

Pneumonia detection on chest X-rays with CNN transfer learning, focused on one question: **is the default 0.5 decision threshold the right one for a medical task?** Instead of reporting accuracy at a fixed threshold, this project sweeps the decision threshold and evaluates each model with a **risk-aware cost metric** in which a missed pneumonia case counts twice as much as a false alarm.

![Python](https://img.shields.io/badge/Python-3.10+-blue) ![TensorFlow](https://img.shields.io/badge/TensorFlow-2.18-ff6f00) ![Domain](https://img.shields.io/badge/Domain-Medical%20Imaging-green)

---

## Dataset

[Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia), a binary task (`NORMAL` vs `PNEUMONIA`).

| Split | Images |
|---|---|
| Train | 5,216 |
| Validation | 16 |
| Test | 624 (390 pneumonia, 234 normal) |

The dataset is not included in this repository.

## Method

1. **Transfer learning.** ImageNet-pretrained backbones are **frozen** and used as feature extractors, with a new head of global average pooling, dropout (0.3) and a sigmoid output. Input 224×224, batch size 32, Adam (lr = 1e-4), binary cross-entropy, 6 epochs.
2. **Probability outputs.** Predicted pneumonia probabilities are saved for the whole test set.
3. **Threshold sweep.** Thresholds from 0.10 to 0.95 (step 0.05) are evaluated for accuracy, precision, recall, F1, false positives (FP) and false negatives (FN).
4. **Cost-based selection.** `Cost = 2 × FN + FP` treats a missed diagnosis as twice as costly as a false alarm. The threshold with the lowest cost is compared against the default 0.5.

Models: MobileNetV2, ResNet50 and VGG16 are evaluated in `results/`. ResNet101 is also configured in the training loop, but no summary table was saved for it.

## Results (test set, 624 images)

| Model | Threshold | Accuracy | Recall | FP | FN | Cost |
|---|---|---|---|---|---|---|
| **ResNet50** | 0.50 (default) | 79.0% | 99.5% | 129 | 2 | 133 |
| **ResNet50** | **0.90 (min cost)** | **87.3%** | 96.2% | **64** | 15 | **94** |
| MobileNetV2 | 0.50 (default) | 79.3% | 91.0% | 94 | 35 | 164 |
| MobileNetV2 | 0.25 (min cost) | 77.2% | 94.6% | 121 | 21 | 163 |
| VGG16 | any | 62.5% / 37.5% | n/a | n/a | n/a | collapsed (see below) |

![Threshold trade-off](results/threshold_tradeoff.png)

### What the experiments show

- **Threshold tuning helped ResNet50 a lot.** Moving from 0.5 to 0.9 cut false positives by about **50%** (129 → 64), raised accuracy from 79.0% to 87.3% and lowered the cost by about **29%** (133 → 94), while recall stayed at 96%. At 0.5 the model was almost always predicting pneumonia, which gave very high recall but a large number of false alarms.
- **MobileNetV2 gained almost nothing.** Its cost is flat across thresholds (163 at best vs 164 at the default). Its errors are not fixed by moving the cutoff, so threshold choice matters most for models whose probabilities are poorly calibrated.
- **Best model depends on the metric.** By cost and accuracy, ResNet50 at a tuned threshold is the best result here. MobileNetV2 is lighter but weaker on this metric.
- **VGG16 did not learn in this setup.** With a frozen backbone and only 6 epochs, it predicted a single class for every image: all pneumonia for thresholds up to 0.75 and all normal from 0.80. Its numbers are shown only for completeness.
- Full threshold-by-threshold metrics are in [`results/`](results/).

## Repository structure

```
medical-image-threshold-optimization/
├── main.ipynb                       # Training, probability extraction, threshold sweep, plots
├── results/
│   ├── summary_table_resnet50.csv   # Metrics per threshold
│   ├── summary_table_mobilenetv2.csv
│   ├── summary_table_vgg16.csv
│   └── threshold_tradeoff.png       # FP, FN and cost vs threshold
└── README.md
```

## Getting started

```bash
git clone https://github.com/Indraneel-Pothuri/medical-image-threshold-optimization.git
cd medical-image-threshold-optimization

pip install tensorflow numpy pandas scikit-learn matplotlib seaborn jupyter
```

1. Download the dataset and set `base_dir` in `main.ipynb` to the folder containing `train/`, `val/` and `test/`.
2. Run the notebook. The first cells train each architecture and save test-set probabilities; the later cells build the threshold tables and plots.

## Limitations

- **Thresholds were selected on the test set.** The provided validation split has only 16 images, so it is too small to tune on. Reported gains are therefore optimistic. A proper replication would hold out a larger validation set from the training data, choose the threshold there, and report test results once.
- Backbones are frozen and trained for only 6 epochs (a quick baseline), and results come from a single run without confidence intervals.
- The 2 × FN weighting is an illustrative assumption; real clinical costs would need to come from domain experts.
- This is a coursework study and not a diagnostic tool.

## Tech stack

Python, TensorFlow / Keras, scikit-learn, NumPy, pandas, Matplotlib, Seaborn

## Author

**Indraneel Pothuri** ([@Indraneel-Pothuri](https://github.com/Indraneel-Pothuri))
