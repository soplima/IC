Yes. Your content is already mostly Markdown, but it contains a few formatting issues (notably the `Plaintext`/`Bash` labels and some LaTeX escaping). Here is a cleaned, ready-to-save `README.md` version:

# Skin Lesion Size Regression with CNN & Optuna

A production-ready deep learning pipeline for predicting skin lesion diameter (`clin_size_long_diam_mm`) from dermoscopic images using a custom residual convolutional neural network built in PyTorch.

The project combines a lightweight CNN architecture, patient-safe data splitting, automated hyperparameter optimization via Optuna, distribution-shift metrics (KLD), and targeted data augmentation to estimate lesion size directly from ISIC images.

## Features

* Custom **Residual CNN (SmallResNet)** designed for regression tasks
* Automated Optuna search over:

  * Learning rate
  * Weight decay
  * Dropout
  * Network-wide activation function (`ReLU`, `GELU`, or `SiLU`)
* **Patient-safe train/validation/test splits** using `GroupShuffleSplit`
* **Target standardization** with automatic inverse transformation during evaluation
* **Targeted data augmentation** for underrepresented lesion sizes, evaluated with and without augmentation
* **Kullback-Leibler Divergence (KLD)** tracking to measure prediction distribution shift
* Balanced mini-batch sampling using `WeightedRandomSampler`
* Per-size-bin relative error (%) evaluation and visualization
* Early stopping based on validation MAE
* Automatic checkpoint saving and GPU acceleration

## Project Structure

```text
one_feat_reg/
│
├── skin_lesion_size/          # Model code: search & training scripts
│   ├── config.py              # Global constants, paths, hardware settings
│   ├── dataset.py             # ISICDataset with HDF5 image decoding
│   ├── models.py              # ResidualBlock and SmallResNet architectures
│   ├── search.py              # Optuna hyperparameter search
│   └── train_best.py          # Final training using best Optuna parameters
│
├── train-image.hdf5           # Image dataset
├── train-metadata.csv         # Metadata
├── optuna.db                  # Optuna study database (persisted, resumable)
│
├── models/
│   └── best_model.pth         # Best model checkpoint
│
├── target_scaler.pkl          # Serialized StandardScaler
├── best_params.json           # Best hyperparameters
├── final_results.txt          # Final evaluation metrics
└── training.log               # Training logs
```

## Model Architecture

The network uses a lightweight residual CNN specifically designed to reduce overfitting while maintaining strong regression performance.

```text
Input Image (139×139×3)
        │
        ▼
Stem Convolution
        │
        ▼
Activation (ReLU / GELU / SiLU)
        │
        ▼
Residual Block 1 ──► MaxPool
        │
        ▼
Residual Block 2 ──► MaxPool
        │
        ▼
Residual Block 3 ──► Adaptive Avg Pool ──► Flatten
                                              │
                                              ▼
                                 Linear ──► Dropout ──► Linear
                                              │
                                              ▼
                                   Predicted Diameter (mm)
```

## Experimental Setup & Comparison

We evaluated two pipeline configurations using the exact same optimal hyperparameter set found by Optuna:

1. **Without Data Augmentation**
   Baseline pipeline using only weighted sampling.

2. **With Targeted Data Augmentation**
   Random rotations, flips, brightness, and contrast adjustments applied strictly to rare lesion sizes (`≤ 2 mm` and `≥ 10 mm`).

### Hyperparameters Selected by Optuna

| Parameter     |       Value |
| ------------- | ----------: |
| Learning Rate | `0.0004296` |
| Channels      |        `32` |
| Hidden Units  |       `256` |
| Dropout       |    `0.1608` |
| Activation    |      `ReLU` |
| Batch Size    |        `64` |
| Weight Decay  |  `0.004751` |

## Overall Results Summary

| Model Configuration             | Best Optuna MAE | Validation MAE |      Test MAE | KLD (`P_pred ∥ Q_train`) |
| ------------------------------- | --------------: | -------------: | ------------: | -----------------------: |
| **Baseline (Median Predictor)** |               — |              — | **1.0750 mm** |                        — |
| **Without Data Augmentation**   |       0.5989 mm |  **0.5686 mm** | **0.5088 mm** |             **0.062722** |
| **With Data Augmentation**      |   **0.5989 mm** |      0.6189 mm |     0.5517 mm |             **0.015225** |

### Key Findings

* **Accuracy Leader:** The pipeline **without data augmentation** achieved the best overall accuracy on the held-out test set, with a **Test MAE of 0.5088 mm**. This represents a **52.7% error reduction** compared to the 1.075 mm median-predictor baseline.
* **Distribution Shift:**

  * **Without Augmentation (`KLD = 0.062722`):** Shows higher divergence in prediction distribution, indicating that the network makes more variable size predictions.
  * **With Augmentation (`KLD = 0.015225`):** Data augmentation acts as a strong regularizer, keeping the predicted size distribution much closer to the true training distribution, although at a slight cost to global MAE (`0.5517 mm`).

## Relative MAE (%) by Lesion Size Bin

The following table shows the **Mean Relative Error (%)** across lesion diameter bins for both configurations.

| Lesion Diameter Bin (mm) | Relative MAE (Without Aug.) | Relative MAE (With Aug.) | Notes                                                 |
| ------------------------ | --------------------------: | -----------------------: | ----------------------------------------------------- |
| **0–2**                  |                      101.5% |                **84.3%** | Augmentation improves tiny lesion accuracy            |
| **2–4**                  |                   **10.0%** |                    11.0% | Mainstream sizes perform exceptionally well           |
| **4–6**                  |                   **13.7%** |                    15.2% | Very low relative error                               |
| **6–8**                  |                   **17.7%** |                    20.0% | Strong baseline accuracy                              |
| **8–10**                 |                   **18.5%** |                    19.4% | Consistent performance                                |
| **10–15**                |                       21.2% |                **20.2%** | Slight improvement with augmentation                  |
| **15–20**                |                       33.3% |                **23.5%** | Augmentation stabilizes large lesions                 |
| **>20**                  |                       57.4% |                **36.4%** | Augmentation significantly reduces extreme-tail error |

## Metric Definitions

### Mean Absolute Error (MAE)

$$
\text{MAE} = \frac{1}{n}\sum_{i=1}^{n} |y_i - \hat{y}_i|
$$

### Relative MAE (%)

$$
\text{Relative Error} =
\frac{|y_i - \hat{y}_i|}{y_i} \times 100
$$

### Kullback-Leibler Divergence (KLD)

$$
\text{KLD}(P_{\text{pred}} \parallel Q_{\text{real}})
=====================================================

\sum_x
P_{\text{pred}}(x)
\log
\left(
\frac{P_{\text{pred}}(x)}
{Q_{\text{real}}(x) + \epsilon}
\right)
$$

KLD measures how much the predicted lesion-size distribution diverges from the ground-truth training-set distribution.

## Running the Pipeline

### 1. Start Hyperparameter Search

From the `skin_lesion_size/` directory:

```bash
python search.py
```

The Optuna study is persisted in `optuna.db`, allowing the search to be resumed.

### 2. Train the Final Model

After the Optuna search has completed:

```bash
python train_best.py
```

The final model checkpoint and evaluation artifacts are saved to the project output directories.

## Generated Artifacts

| File                           | Description                                           |
| ------------------------------ | ----------------------------------------------------- |
| `target_scaler.pkl`            | Serialized target `StandardScaler`                    |
| `optuna.db`                    | Resumable SQLite Optuna study                         |
| `models/best_model.pth`        | Final trained model weights                           |
| `results/final_results.txt`    | Final MAE, parameters, and KLD metrics                |
| `results/mae_per_size_bin.png` | Bar plot showing mean relative error (%) per size bin |
| `results/mae_per_bin.csv`      | Full tabular metrics breakdown by lesion-size range   |

## Technologies

* **Python**
* **PyTorch**
* **Optuna**
* **scikit-learn**
* **HDF5**
* **NumPy**
* **Pandas**
* **Matplotlib**
* **CUDA** (when available)

## Dataset

The pipeline is designed around dermoscopic images and metadata from the **ISIC dataset**, using `clin_size_long_diam_mm` as the regression target.

The dataset contains:

* Dermoscopic images stored in HDF5 format
* Patient identifiers used for group-aware splitting
* Lesion metadata
* Clinical lesion diameter measurements in millimeters

## Reproducibility

The pipeline is designed to support reproducible experimentation through:

* Patient-level data splitting
* Persisted Optuna studies
* Saved optimal hyperparameters
* Serialized target scaler
* Saved model checkpoints
* Training logs
* Per-bin evaluation metrics

This prevents information from the same patient from appearing across multiple dataset splits and allows experiments to be resumed without restarting the hyperparameter search.

## Results at a Glance

The best overall configuration was the **model without targeted data augmentation**, achieving:

* **Test MAE:** `0.5088 mm`
* **Validation MAE:** `0.5686 mm`
* **KLD:** `0.062722`
* **Baseline MAE:** `1.0750 mm`
* **Error reduction vs. baseline:** `52.7%`

Targeted augmentation produced a higher overall Test MAE of `0.5517 mm`, but substantially improved performance on the extreme lesion-size tails:

* `15–20 mm`: **23.5%** vs. `33.3%`
* `>20 mm`: **36.4%** vs. `57.4%`
* `0–2 mm`: **84.3%** vs. `101.5%`

This indicates that targeted augmentation trades some global accuracy for substantially better robustness on underrepresented lesion sizes.
