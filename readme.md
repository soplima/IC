# Skin Lesion Size Regression with CNN

A deep learning project for predicting lesion size (`clin_size_long_diam_mm`) from dermoscopic images using a convolutional neural network with residual connections built in PyTorch.

The model is trained on ISIC skin lesion images stored in HDF5 format and performs regression to estimate lesion diameter in millimeters.

## Project Overview

This project uses a custom lightweight Residual CNN architecture (`SmallResNet`) to predict lesion size from medical images.

Key characteristics:

* Custom CNN with residual blocks
* Regression task (predict lesion diameter in mm)
* Group-based train/validation/test split using patient IDs
* Balanced sampling between cancer and non-cancer patients
* Target normalization using `StandardScaler`
* Early stopping based on validation MAE
* GPU acceleration with CUDA
* Model checkpointing and metric logging

## Dataset

The project uses metadata and image files from the ISIC dataset.

Expected files:

```text
train-image.hdf5
test-image.hdf5
train-metadata.csv
test-metadata.csv
sample_submission.csv
```

### Prediction Target

The model predicts:

```text
clin_size_long_diam_mm
```

which corresponds to the lesion’s long diameter in millimeters.

## Project Structure

```text
one_feat_reg/
│── cnn.py
│── evaluate.py
│── visualize_model.py
│── check.py
│
│── train-image.hdf5
│── test-image.hdf5
│── train-metadata.csv
│── test-metadata.csv
│── sample_submission.csv
│
│── best_model.pth
│── best_metrics.csv
│── metrics.csv
│── training.log
│── validation_curve.png
│── residual_plot.png
│
│── model_architecture/
│── models/
│
│── requirements.txt
│── venv/
```

## Model Architecture

The network uses a lightweight residual CNN:

### Architecture

* Initial convolution layer
* 3 residual blocks
* Max pooling downsampling
* Adaptive average pooling
* Fully connected regression head

### Model Pipeline

```text
Input Image (139x139x3)
        ↓
Conv2D (32 channels)
        ↓
Residual Block
        ↓
MaxPool
        ↓
Residual Block
        ↓
MaxPool
        ↓
Residual Block
        ↓
AdaptiveAvgPool
        ↓
Fully Connected Layers
        ↓
Regression Output (1 value)
```

## Data Processing

Images are:

1. Loaded from HDF5 storage
2. Decoded with OpenCV
3. Resized to `139×139`
4. Converted to tensors
5. Normalized to `[0,1]`

Target values are standardized using:

```python
StandardScaler()
```

before training and transformed back into millimeters for evaluation.

## Training Strategy

### Data Split

The dataset is split using:

```python
GroupShuffleSplit
```

to avoid patient data leakage.

Split strategy:

* 80% train/validation
* 20% test
* Validation split inside training set

Patients are grouped by:

```text
patient_id
```

### Balancing

The training set is balanced by selecting an equal number of:

* Cancer patients (`target == 1`)
* Non-cancer patients (`target == 0`)

### Hyperparameters

```python
BATCH_SIZE = 64
EPOCHS = 500
LR = 1e-3
patience = 50
```

### Loss Function

The model optimizes:

```python
nn.L1Loss()
```

(MAE loss in normalized target space)

### Optimizer

```python
Adam
```

with learning rate:

```text
1e-3
```

## Installation

### 1. Clone repository

```bash
git clone <your-repository-url>
cd one_feat_reg
```

### 2. Create virtual environment

Linux/macOS:

```bash
python -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

## Requirements

Core dependencies:

```text
torch
numpy
pandas
opencv-python
h5py
matplotlib
scikit-learn
tqdm
graphviz
torchview
```

## Running the Project

### Train the model

```bash
python cnn.py
```

Training will:

* Save model checkpoints
* Save best model
* Generate training logs
* Save learning curves
* Compute validation metrics

### Evaluate model

```bash
python evaluate.py
```

### Visualize architecture

```bash
python visualize_model.py
```

## Outputs

Generated artifacts:

| File                   | Description                     |
| ---------------------- | ------------------------------- |
| `best_model.pth`       | Best trained model              |
| `metrics.csv`          | Training/validation MAE history |
| `best_metrics.csv`     | Best epoch metrics              |
| `training.log`         | Training logs                   |
| `validation_curve.png` | Learning curve                  |
| `residual_plot.png`    | Residual analysis               |

## Evaluation Metric

Performance is measured using:

```text
MAE (Mean Absolute Error)
```

reported in:

```text
millimeters (mm)
```

instead of normalized values.

Example output:

```text
FINAL RESULTS (IN MM)
Best Epoch: 32
Best Val MAE: 1.84
Test MAE: 1.92
```

## GPU Support

The project automatically detects CUDA availability.

Example:

```python
torch.cuda.is_available()
```

If available, training runs on GPU.

## Future Improvements

Possible extensions:

* Data augmentation
* Transfer learning (EfficientNet / ResNet)
* Mixed precision training (AMP)
* Learning rate scheduling
* K-fold cross validation
* Deeper residual architecture
* Multi-feature prediction

## License

This project is intended for academic and research purposes.
