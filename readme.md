# Skin Lesion Size Regression with CNN & Optuna

A production-ready deep learning pipeline for predicting skin lesion diameter (`clin_size_long_diam_mm`) from dermoscopic images using a custom residual convolutional neural network built in PyTorch.

The project combines a lightweight CNN architecture, patient-safe data splitting, and automated hyperparameter optimization via Optuna to estimate lesion size directly from ISIC images.

---

## Features

- Custom **Residual CNN (SmallResNet)** designed for regression tasks
- Automated Optuna search over learning rate, weight decay, dropout, and network-wide activation function (ReLU, GELU or SiLU)
- **Patient-safe train/validation/test splits** using `GroupShuffleSplit`
- **Target standardization** with automatic inverse transformation during evaluation
- Targeted data augmentation for underrepresented lesion sizes
- Balanced mini-batch sampling using `WeigaYes. Your content is already mostly Markdown, but it contains a few formatting issues (notably the `Plaintext`/`Bash` labels and some LaTeX escaping). Here is a cleaned, ready-to-save `README.md` version:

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
htedRandomSampler`
- Per-size-bin evaluation with detailed test metrics and visualization
- Early stopping based on validation MAE
- Automatic checkpoint saving
- GPU acceleration when available
- Modular and maintainable codebase

---

## Project Structure

```text
one_feat_reg/
│
├── skin_lesion_size/          # Model code: search & training scripts
│   ├── config.py               # Global constants, paths, hardware settings
│   ├── dataset.py               # ISICDataset with HDF5 image decoding
│   ├── models.py                # ResidualBlock and SmallResNet architectures
│   ├── search.py                 # Optuna hyperparameter search (standalone, resumable)
│   └── train_best.py             # Final training using best params found by Optuna
│
├── train-image.hdf5           # Image dataset 
├── train-metadata.csv         # Metadata
├── optuna.db                   # Optuna study database (persisted, resumable)
│
├── models/
│   └── best_model.pth          # Best model checkpoint
│
├── target_scaler.pkl           # Serialized StandardScaler
├── best_params.json            # Best hyperparameters
├── final_results.txt           # Final evaluation metrics
└── training.log                 # Training logs
```

---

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
Residual Block 1
        │
     MaxPool
        │
        ▼
Residual Block 2
        │
     MaxPool
        │
        ▼
Residual Block 3
        │
        ▼
Adaptive Average Pooling
        │
        ▼
Flatten
        │
        ▼
Linear
        │
Activation (ReLU / GELU / SiLU)
        │
Dropout
        │
Linear
        │
        ▼
Predicted Lesion Diameter
```

---

## Data Processing Pipeline

### Image Processing

Images are:

1. Loaded directly from compressed HDF5 byte streams
2. Decoded using OpenCV
3. Resized to **139 × 139**
4. Scaled to **[0, 1]**
5. Normalized using predefined ISIC channel statistics

### Data Augmentation

To improve generalization on underrepresented lesion sizes, data augmentation is selectively applied during training.

Only lesions with diameters:

- ≤ 2 mm
- ≥ 10 mm

receive random augmentations, including:

- Horizontal flip
- Vertical flip
- Random rotation (±20°)
- Random brightness adjustment
- Random contrast adjustment

Common lesion sizes remain unmodified. Validation and test images are never augmented.

### Target Processing

The target variable:

```python
clin_size_long_diam_mm
```

is standardized using `StandardScaler` fitted on the training partition only.

For validation and testing:

- Predictions are inverse-transformed
- Metrics are reported in real millimeters

This ensures stable optimization while preserving meaningful real-world evaluation.

---

## Patient-Safe Splitting

To eliminate patient leakage, the pipeline uses:

```python
GroupShuffleSplit
```

with patient identifiers as grouping variables.

This guarantees that images from the same patient never appear in multiple dataset partitions.

The same `random_state=42` split logic is used in both `search.py` and `train_best.py`, so the train/validation/test partitions are identical across both scripts even though they run independently.

---

## Training Set Balancing

The lesion diameter distribution is highly imbalanced. Most lesions are relatively small, with approximately 69% of the training samples having a diameter below 4 mm, while lesions larger than 15 mm represent less than 0.2% of the dataset.

Training directly on this distribution would bias the model toward the most common lesion sizes, making it difficult to learn meaningful representations for larger lesions.

To mitigate this issue, the training pipeline uses PyTorch's `WeightedRandomSampler`. Lesion diameters are first grouped into coarse size bins, and each training sample is assigned a weight inversely proportional to the frequency of its corresponding bin:

weights = len(train_df_final) / counts

where counts is the number of training samples in each size bin.

During training, the sampler draws examples with replacement, increasing the probability of selecting rare lesion sizes while reducing the dominance of the most frequent ones. As a result, each mini-batch contains a much more balanced distribution of lesion sizes.

The training samples are divided into the following size bins:

| Lesion Diameter (mm) | Bin |
|----------------------|-----|
| 0–2 | 0 |
| 2–4 | 1 |
| 4–6 | 2 |
| 6–8 | 3 |
| 8–10 | 4 |
| 10–15 | 5 |
| 15–20 | 6 |
| >20 | 7 |

This balancing strategy is applied only to the training set. Validation and test sets preserve the original data distribution so that model performance is evaluated under realistic conditions.

## Learning Curve

![Learning Curve](results/results_com_data_augmentation/learning_curve.png)

---

## Hyperparameter Optimization

**Hyperparameter search now runs as a fully independent, long-lived process (`search.py`), decoupled from final model training (`train_best.py`).** This means:

- The search does **not** need to "finish" before you can train a final model. `train_best.py` simply reads whatever the best trial is *so far* from the Optuna study.
- The study is persisted to `optuna.db` (SQLite), so the search can be stopped (`Ctrl+C`) and resumed at any time without losing progress — `load_if_exists=True` picks up exactly where it left off.
- You can leave `search.py` running in the background (e.g. in `tmux`/`screen`, or as a background job) for as long as you want — hours, days, or indefinitely — while periodically running `train_best.py` to train and evaluate a final model on the best parameters found up to that point.
- `search.py` runs with a very high `n_trials` (effectively unbounded) precisely so that it is *not* meant to run to completion. Treat it as an always-on search you stop manually whenever you're satisfied with the results.

### Search Space

The Optuna search space was refined based on previous experiments to focus on the most promising model configuration and reduce unnecessary exploration.

| Parameter | Values |
|------------|----------|
| Learning Rate | `1e-4` → `8e-4` (log scale) |
| Weight Decay | `5e-4` → `5e-3` (log scale) |
| Base Channels | `[32]` |
| Hidden Units | `[256]` |
| Dropout | `0.0` → `0.4` |
| Activation Function | `relu`, `gelu`, `silu` |
| Batch Size | `[64]` |

The search now focuses on optimizing regularization and activation behavior while keeping the best-performing architecture fixed.

### Pruning

The optimization process uses:

```python
MedianPruner
```

to terminate poorly performing trials early and accelerate convergence.

---

## Workflow

The workflow is now split into two independent stages instead of a single monolithic pipeline:

### 1. Hyperparameter Search (`search.py`)

Runs continuously, exploring the search space and logging every trial to `optuna.db`:

1. Dataset loading
2. Patient-safe train/validation split
3. Target standardization (scaler saved to `target_scaler.pkl`)
4. Optuna hyperparameter search with pruning
5. Continuous logging of trial results to `training.log` and `optuna.db`

This process can be safely interrupted and resumed at any point — it is designed to run "freely" in the background rather than block on a fixed number of trials.

### 2. Final Training (`train_best.py`)

Can be run at any time, independently of whether the search is still running:

1. Loads the current best parameters from the Optuna study (`optuna.db`)
2. Rebuilds the same patient-safe train/validation/test split
3. Trains the final model using those parameters
4. Applies early stopping based on validation MAE
5. Saves the best checkpoint (`models/best_model.pth`)
6. Evaluates on the held-out test set
7. Computes detailed per-size-bin evaluation metrics
8. Generates evaluation plots
9. Saves prediction analyses and summary reports

You can re-run `train_best.py` as many times as you like as the search improves in the background, each time picking up the latest best parameters.

---

## Installation

### Clone the Repository

```bash
git clone <your-repository-url>
cd isic_project
```

### Create a Virtual Environment

Linux/macOS:

```bash
python -m venv venv
source venv/bin/activate
```

Windows:

```bash
venv\Scripts\activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Required Packages

```text
torch
numpy
pandas
opencv-python
h5py
scikit-learn
tqdm
optuna
joblib
```

---

## Running the Pipeline

The search and final training steps are run separately and independently.

### Step 1 — Start (or resume) the hyperparameter search

```bash
python search.py
```

- Runs indefinitely by design (very large `n_trials`).
- Safe to stop anytime with `Ctrl+C` — progress is saved to `optuna.db`.
- Safe to run in the background, e.g.:

```bash
nohup python search.py > search.out 2>&1 &
```

or inside `tmux`/`screen` for long-running sessions.

### Step 2 — Train the final model with the current best parameters

Whenever you want a final model (the search can still be running or already stopped):

```bash
python train_best.py
```

This will automatically:

- Load the best parameters found so far by `search.py`
- Split the dataset (same patient-safe split)
- Train the final model with early stopping
- Save checkpoints
- Evaluate on the test set
- Generate all output artifacts

You can repeat Step 2 as often as you like as `search.py` keeps finding better parameters in the background.

---

## Generated Artifacts

| File | Description | Produced by |
|--------|-------------|-------------|
| `target_scaler.pkl` | Fitted scaler used for target normalization | `search.py` |
| `optuna.db` | Full, resumable Optuna study history | `search.py` |
| `training.log` | Training and optimization logs | `search.py` / `train_best.py` |
| `best_params.json` | Best hyperparameters found by Optuna so far | `train_best.py` |
| `models/best_model.pth` | Best model weights from final training | `train_best.py` |
| `final_results.txt` | Final evaluation metrics | `train_best.py` |

---

## Evaluation Metric

Model performance is measured using **Mean Absolute Error (MAE)** in millimeters:

```math
MAE = \frac{1}{n}\sum_{i=1}^{n}|y_i - \hat{y}_i|
```

where:

- `yᵢ` = true lesion size
- `ŷᵢ` = predicted lesion size

Lower values indicate better predictive performance.

## Detailed Test Evaluation

Besides the overall test MAE, the pipeline performs a detailed error analysis.

After testing, predictions are grouped according to lesion diameter, and the following statistics are computed for each size range:

- Number of samples
- Mean Absolute Error (MAE)
- Standard deviation of the error
- Median error
- Maximum error

The results are exported to:

- `mae_per_size_bin.csv`
- `mae_per_size_bin.png`

This allows verifying whether improvements obtained through balanced sampling and targeted data augmentation translate into better performance on rare lesion sizes, rather than only improving the global MAE.

## Baseline Definition (Important)

To properly evaluate whether the model learns useful information from images, we compare it against a constant prediction baseline.

The baseline used here is the median of the training target values:

> A model that ignores the image entirely and always predicts the same value (the median lesion size from the training set).

This is a strong and standard baseline for MAE because:

- For MAE, the median minimizes the expected absolute error
- It represents the best possible constant prediction without using input features
- Any improvement over this baseline indicates that the model is extracting information from the images

- **Baseline value (median predictor):** 1.075 mm

---

## Baseline Comparison (MAE)

| CNN Test MAE | Interpretation |
|--------------|----------------|
| > 1.075 mm   | Worse than a model that ignores images and always predicts the median |
| ≈ 1.075 mm   | No meaningful information extracted from images |
| 1.00 mm      | Small improvement (~7%) |
| 0.95 mm      | Noticeable improvement (~12%) |
| 0.90 mm      | Strong improvement (~16%) |
| 0.80 mm      | Very strong improvement (~26%) |

---

## How to interpret results

- Results close to the baseline indicate that image features provide limited additional information for this task.
- Improvements below ~10% are typically marginal.
- Improvements above ~15–20% suggest the model is learning meaningful visual structure related to lesion size.

---

## Example Results

```text
Best Optuna MAE: 0.5989 mm

Best Parameters:
{
    "lr": 0.000429654,
    "channels": 32,
    "hidden": 256,
    "dropout": 0.16083,
    "activation": "relu",
    "batch_size": 64,
    "weight_decay": 0.004751
}

Validation MAE: 0.8437 mm
Test MAE: 0.7412 mm
```

---

## Final Results

The best model identified through Optuna achieved the following performance:

| Metric | Value |
|--------|------:|
| Best Optuna MAE | **0.5989 mm** |
| Validation MAE | **0.8437 mm** |
| Test MAE | **0.7412 mm** |

Compared with the constant median baseline (1.075 mm), the proposed CNN reduced the prediction error by approximately **31%**, demonstrating that the network successfully learns meaningful visual information related to lesion size rather than relying on the average lesion diameter.

The final test MAE was slightly lower than the validation MAE, suggesting that the model generalizes well to unseen patients without evidence of severe overfitting.

## Performance Across Lesion Sizes

To better understand model behavior, prediction errors were analyzed across different lesion diameter ranges.

| Lesion Diameter (mm) | Samples | MAE (mm) |
|----------------------|--------:|---------:|
| 0–2 | 481 | 1.41 |
| 2–4 | 55,706 | 0.64 |
| 4–6 | 17,559 | 0.77 |
| 6–8 | 4,900 | 1.11 |
| 8–10 | 1,708 | 1.44 |
| 10–15 | 1,024 | 2.05 |
| 15–20 | 151 | 4.01 |
| >20 | 16 | 9.33 |

The model achieves its lowest prediction error for lesions between **2 and 6 mm**, which also represent the majority of the dataset. Prediction accuracy decreases progressively as lesion diameter increases, with the largest errors occurring for lesions larger than 15 mm.

This behavior closely follows the underlying data distribution, where very large lesions are extremely rare. Although balanced sampling and targeted data augmentation expose the model to these lesions more frequently during training, they cannot compensate for the limited diversity of available examples.

## Performance Across Lesion Sizes

![MAE](results/results_com_data_augmentation/mae_per_size_bin.png)

## Error Analysis

Inspection of individual predictions revealed two consistent error patterns.

First, very large lesions were systematically **underestimated**. For example, lesions with true diameters above 20 mm were frequently predicted between approximately 5 and 10 mm. This behavior indicates regression toward the mean, where predictions are biased toward the most frequently observed lesion sizes.

Second, a small number of very small lesions were substantially **overestimated**. These cases were rare and may correspond to atypical images, annotation errors, or other outliers that warrant further inspection.

Despite these extreme cases, the vast majority of predictions were considerably more accurate. Many lesions in the dominant 2–6 mm range were predicted with errors well below 1 mm, and numerous examples exhibited errors close to numerical precision.

Overall, the error analysis suggests that the proposed CNN effectively captures lesion size for common cases while remaining limited by the scarcity of very large lesions in the training data.

## Prediction Error Distribution

![Prediction Histogram](results/results_com_data_augmentation/prediction_histogram.png)


## Reproducibility

To ensure reproducibility, the pipeline automatically saves:

- Hyperparameter configurations
- Model checkpoints
- Training logs
- Target scaling parameters
- The full, resumable Optuna study (`optuna.db`)

This enables exact experiment replication and deployment-ready inference, even across interrupted and resumed search sessions.

## Limitations and Future Work

Although the proposed training strategy combines weighted sampling, targeted data augmentation, and automated hyperparameter optimization, the lesion size distribution remains highly imbalanced. Lesions larger than 15 mm account for only a very small fraction of the available dataset, limiting the model's ability to learn representative visual patterns for these cases.

Balanced sampling improves the probability of observing rare lesions during training but does not generate additional visual diversity. Consequently, prediction performance degrades for the largest lesion categories, where only a handful of examples are available.

Future work could investigate:

- Collecting additional large-lesion images.
- More advanced augmentation techniques.
- Weighted regression losses that place greater emphasis on rare lesion sizes.
- Transfer learning using pretrained CNN backbones.
- Multi-task learning that jointly predicts lesion size and additional clinical attributes.