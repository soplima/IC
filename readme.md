# Skin Lesion Size Regression with CNN & Optuna

A production-ready deep learning pipeline for predicting skin lesion diameter (`clin_size_long_diam_mm`) from dermoscopic images using a custom residual convolutional neural network built in PyTorch.

The project combines a lightweight CNN architecture, patient-safe data splitting, and automated hyperparameter optimization via Optuna to estimate lesion size directly from ISIC images.

---

## Features

- Custom **Residual CNN (SmallResNet)** designed for regression tasks
- Automated **hyperparameter optimization** using Optuna
- **Patient-safe train/validation/test splits** using `GroupShuffleSplit`
- **Target standardization** with automatic inverse transformation during evaluation
- Early stopping based on validation MAE
- Automatic checkpoint saving
- GPU acceleration when available
- Modular and maintainable codebase

---

## Project Structure

```text
isic_project/
│
├── config.py                # Global constants, paths, hardware settings
├── dataset.py               # ISICDataset with HDF5 image decoding
├── models.py                # ResidualBlock and SmallResNet architectures
├── pipeline.py              # Training & Optuna orchestration
│
├── train-image.hdf5         # Image dataset (user provided)
├── train-metadata.csv       # Metadata
├── optuna.db                # Optuna study database
│
├── models/
│   └── best_model.pth       # Best model checkpoint
│
├── target_scaler.pkl        # Serialized StandardScaler
├── best_params.json         # Best hyperparameters
├── final_results.txt        # Final evaluation metrics
└── training.log             # Training logs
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
Residual Block 1
(Base Channels)
        │
     MaxPool
        │
        ▼
Residual Block 2
(Channels × 2)
        │
     MaxPool
        │
        ▼
Residual Block 3
(Channels × 4)
        │
        ▼
AdaptiveAvgPool2D (1×1)
        │
        ▼
Flatten
        │
        ▼
Linear → ReLU → Linear
        │
        ▼
Regression Output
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

---

## Hyperparameter Optimization

Optuna performs an automated search before final model training.

### Search Space

| Parameter | Values |
|------------|----------|
| Learning Rate | `1e-5` → `1e-2` (log scale) |
| Weight Decay | `1e-8` → `1e-2` (log scale) |
| Base Channels | `[16, 32, 64]` |
| Hidden Units | `[128, 256, 512]` |
| Batch Size | `[64, 128, 256]` |

### Pruning

The optimization process uses:

```python
MedianPruner
```

to terminate poorly performing trials early and accelerate convergence.

---

## Training Workflow

The complete pipeline performs:

1. Dataset loading
2. Patient-safe train/validation/test splitting
3. Target standardization
4. Optuna hyperparameter optimization
5. Final model training
6. Early stopping
7. Best-model checkpointing
8. Test-set evaluation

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

Run the complete workflow:

```bash
python pipeline.py
```

This will automatically:

- Split the dataset
- Optimize hyperparameters
- Train the final model
- Save checkpoints
- Evaluate on the test set
- Generate all output artifacts

---

## Generated Artifacts

| File | Description |
|--------|-------------|
| `target_scaler.pkl` | Fitted scaler used for target normalization |
| `best_params.json` | Best hyperparameters found by Optuna |
| `models/best_model.pth` | Best model weights |
| `optuna.db` | Full Optuna study history |
| `training.log` | Training and optimization logs |
| `final_results.txt` | Final evaluation metrics |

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
Best Optuna MAE: 1.8412

Best Parameters:
{
  "lr": 0.00034,
  "channels": 32,
  "hidden": 256,
  "batch_size": 128,
  "weight_decay": 1e-05
}

Test MAE: 1.9204 mm
```

---

## Reproducibility

To ensure reproducibility, the pipeline automatically saves:

- Hyperparameter configurations
- Model checkpoints
- Training logs
- Target scaling parameters

This enables exact experiment replication and deployment-ready inference.