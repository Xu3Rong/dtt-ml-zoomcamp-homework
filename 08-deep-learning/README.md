# ML Zoomcamp 2026 — Homework 8: Neural Networks & Deep Learning

A reproducible binary image classification project built with **PyTorch** to classify **curly** (`0`) and **straight** (`1`) hair images. This repository implements the 2026 ML Zoomcamp reference pipeline, comparing a baseline Convolutional Neural Network (CNN) against a regularized model trained with data augmentation.

---

## Project Structure

```text
├── homework8.ipynb           # Main notebook: data download, model definition, training & evaluation
├── history_baseline.json     # Metrics across 10 baseline epochs (train/eval loss & accuracy)
├── history_augmented.json    # Metrics across 10 augmented epochs (train/eval loss & accuracy)
└── README.md                 # Project overview, setup instructions, and results summary
```

---

## Dataset

The dataset consists of a fixed split of **1,001 valid RGB images** (`1,002` files total in the archive; 1 GIF file is ignored by `torchvision.datasets.ImageFolder`). Classes are assigned alphabetically: `curly = 0`, `straight = 1`.

| Split | Curly (`0`) | Straight (`1`) | Total |
| :--- | :---: | :---: | :---: |
| **Train** | 410 | 390 | **800** |
| **Held-out Evaluation** | 103 | 98 | **201** |

* **Archive:** `data.zip` ([Download Link](https://github.com/SVizor42/ML_Zoomcamp/releases/download/straight-curly-data/data.zip))
* **SHA-256 Checksum:** `9e53453e3017502f22860cb08558f0cdb343e102fb61feab75960616185e7d67`

---

## Model Architecture & Training Setup

### `HairModel` Architecture
* **Input:** `(3, 200, 200)` resized with bilinear interpolation and normalized using ImageNet statistics (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`).
* **Conv Block:** `nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=0)` $\rightarrow$ `ReLU` $\rightarrow$ `nn.MaxPool2d(kernel_size=2)` (output feature map: `32 × 99 × 99 = 313,632`).
* **Classifier Head:** `nn.Linear(313632, 64)` $\rightarrow$ `ReLU` $\rightarrow$ `nn.Linear(64, 1)` (outputs raw logits).
* **Total Trainable Parameters:** `20,073,473`

### Hyperparameters & Reproducibility
* **Loss Function:** `nn.BCEWithLogitsLoss()`
* **Optimizer:** `torch.optim.SGD(lr=0.002, momentum=0.8)`
* **Batch Size:** `20` (`num_workers=0`)
* **Determinism:** Fixed random seed (`SEED = 42`) across Python, NumPy, PyTorch, and the training `DataLoader` generator, executed on CPU (`torch.use_deterministic_algorithms(True)`).

---

## Experiment Results & Key Takeaways

Training is split into two consecutive 10-epoch phases using the same model and optimizer state:

1. **Baseline Phase (Epochs 1–10):** Trained without augmentation. The model quickly overfits the training set (`train_acc` climbs from `64.50%` to `93.87%`), while held-out evaluation loss degrades from `0.6010` to `1.0212`.
2. **Augmented Phase (Epochs 11–20):** Applies `RandomRotation(50, NEAREST)`, `RandomResizedCrop(200, scale=(0.9, 1.0), ratio=(0.9, 1.1), BILINEAR)`, and `RandomHorizontalFlip()` to the training set while keeping the evaluation set untouched. Data augmentation curbs overfitting, reducing evaluation loss down to `0.5377` and pushing evaluation accuracy to `73.13%` by the final epoch.

### Homework Answers Summary

| Question | Metric / Description | Raw Value | Submitted Answer |
| :--- | :--- | :---: | :---: |
| **Q1** | Loss function matching raw scalar logit output | — | `nn.BCEWithLogitsLoss()` |
| **Q2** | Total trainable parameters (weights + biases) | `20073473` | `20073473` |
| **Q3** | Median of baseline `train_accuracy` | `0.808125` | `0.81` |
| **Q4** | Population standard deviation (`ddof=0`) of baseline `train_loss` | `0.139341` | `0.139` |
| **Q5** | Mean of augmented `evaluation_loss` | `0.609124` | `0.609` |
| **Q6** | Mean of last 5 augmented `evaluation_accuracy` epochs (Epochs 6–10) | `0.699502` | `0.70` |

---

## How to Reproduce

1. **Install the reference CPU dependencies** (Python 3.11–3.13):
   ```bash
   pip install torch==2.9.0+cpu torchvision==0.24.0+cpu numpy==2.3.3 Pillow==11.3.0 --extra-index-url https://download.pytorch.org/whl/cpu
   ```

2. **Run the notebook:**
   Open `homework8.ipynb` and execute the cells sequentially to:
   * Download, verify the SHA-256 checksum, and extract `data.zip` into `./data`.
   * Run the 10-epoch baseline training (`history_baseline.json`).
   * Continue training for 10 augmented epochs (`history_augmented.json`) and compute metrics Q1–Q6.