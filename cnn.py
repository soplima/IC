# %%
import os
import json
import joblib
import pandas as pd
import numpy as np
import torch
import cv2
import h5py
import logging
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupShuffleSplit
import matplotlib
import optuna

matplotlib.use("Agg")
# %%
print("CUDA disponível:", torch.cuda.is_available())
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
print("Device atual:", torch.device("cuda" if torch.cuda.is_available() else "cpu"))
print(torch.cuda.memory_allocated())
print(torch.cuda.memory_reserved())
# %%
logging.basicConfig(
    filename="training.log",
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)


def objetivo(trial):
    """
    Optuna objective function.

    For each trial:
    1. Sample a set of hyperparameters.
    2. Create dataloaders.
    3. Build a model using sampled parameters.
    4. Train for SEARCH_EPOCHS epochs.
    5. Compute validation MAE in real millimeters.
    6. Return the best validation MAE achieved.

    Optuna will try many trials and keep the parameter
    combination that minimizes validation MAE.
    """

    # Learning rate for AdamW optimizer.
    # update =
    #     learning_rate
    #     × adjusted_gradient
    # generally improves generalization
    lr = trial.suggest_float("lr", 1e-5, 1e-2, log=True)
    # Base number of convolution channels.
    channels = trial.suggest_categorical("channels", [16, 32, 64])
    # Hidden layer size in regression head.
    hidden = trial.suggest_categorical("hidden", [128, 256, 512])
    # Number of samples processed per gradient step.
    batch_size = trial.suggest_categorical("batch_size", [64, 128, 256])
    # L2 regularization strength.
    weight_decay = trial.suggest_float(
        "weight_decay",
        1e-8,
        1e-2,
        log=True,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    model = SmallResNet(
        channels=channels,
        hidden=hidden,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=weight_decay,
    )

    # - L2 for small errors
    # - L1 for large errors
    criterion = nn.SmoothL1Loss(beta=0.5)

    # Best validation score seen during this trial.
    best_val = float("inf")

    for epoch in range(SEARCH_EPOCHS):
        model.train()

        for imgs, labels in train_loader:
            imgs = imgs.to(device)
            labels = labels.to(device).view(-1, 1)

            preds = model(imgs)

            loss = criterion(preds, labels)

            # Backpropagation
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        model.eval()

        val_maes = []

        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs = imgs.to(device)
                labels = labels.to(device).view(-1, 1)

                preds = model(imgs)

                preds_real = target_scaler.inverse_transform(preds.cpu().numpy())

                labels_real = target_scaler.inverse_transform(labels.cpu().numpy())

                mae = np.mean(np.abs(preds_real - labels_real))

                val_maes.append(mae)

        val_mae = np.mean(val_maes)

        best_val = min(best_val, val_mae)

        trial.report(val_mae, epoch)

        if trial.should_prune():
            del optimizer
            del criterion
            del model
            torch.cuda.empty_cache()
            raise optuna.TrialPruned()

    del train_loader
    del val_loader
    del model
    torch.cuda.empty_cache()

    return best_val


study = optuna.create_study(
    study_name="isic_regression",
    storage="sqlite:///optuna.db",
    load_if_exists=True,
    direction="minimize",
    pruner=optuna.pruners.MedianPruner(),
)


def log(msg):
    print(msg)
    logging.info(msg)


# %%
BATCH_SIZE = 256
SEARCH_EPOCHS = 15
PATIENCE = 20
EPOCHS = 500
MODELS_DIR = "models"
MEAN = torch.tensor([0.69545362, 0.51893698, 0.41532722], dtype=torch.float32).view(
    3, 1, 1
)

STD = torch.tensor([0.14249375, 0.13443020, 0.12528705], dtype=torch.float32).view(
    3, 1, 1
)
os.makedirs(MODELS_DIR, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
num_workers = min(4, os.cpu_count() or 1)


HDF5_PATH = "train-image.hdf5"


# %%
"""
    Custom PyTorch dataset.

    Responsibilities:
    - Read image metadata from a dataframe.
    - Load compressed image bytes from HDF5.
    - Decode JPEG/PNG bytes into RGB images.
    - Resize images.
    - Normalize image pixels.
    - Scale regression target using training-set statistics.
    """


class ISICDataset(Dataset):
    def __init__(self, df, hdf5_path, target_scaler, transform=None):
        self.df = df.reset_index(drop=True)
        self.hdf5_path = hdf5_path
        self.transform = transform

        self.target_mean = target_scaler.mean_[0]
        self.target_scale = target_scaler.scale_[0]

        self.hdf5 = None

    def __del__(self):
        if self.hdf5 is not None:
            self.hdf5.close()

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        # Open HDF5 file only once per worker process.
        if self.hdf5 is None:
            self.hdf5 = h5py.File(self.hdf5_path, "r")

        row = self.df.iloc[idx]
        img_id = row["isic_id"]
        img_bytes = self.hdf5[img_id][()]

        # converter bytes -> numpy array
        image = np.frombuffer(img_bytes, np.uint8)

        # decodificar imagem
        image = cv2.imdecode(
            image,
            cv2.IMREAD_COLOR,
        )

        image = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB,
        )

        image = cv2.resize(
            image,
            (139, 139),
        )

        # converter para tensor
        image = torch.tensor(image, dtype=torch.float32).permute(2, 0, 1) / 255.0

        image = (image - MEAN) / STD

        label_raw = row["clin_size_long_diam_mm"]
        label_scaled = (label_raw - self.target_mean) / self.target_scale

        label = torch.tensor(label_scaled, dtype=torch.float32)

        return image, label


class ResidualBlock(nn.Module):
    """
    Basic ResNet block.

    Structure:
        Conv -> BN -> ReLU
        Conv -> BN
        Add shortcut
        ReLU

    Shortcut allows gradients to flow through deeper networks.
    """

    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)

        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)

        self.bn1 = nn.BatchNorm2d(out_channels)
        self.bn2 = nn.BatchNorm2d(out_channels)

        if in_channels != out_channels:
            self.shortcut = nn.Conv2d(in_channels, out_channels, 1)
        else:
            self.shortcut = nn.Identity()

    def forward(self, x):
        identity = self.shortcut(x)

        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))

        out += identity

        return F.relu(out)


class SmallResNet(nn.Module):
    """
    Small ResNet for regression.

    Pipeline:

    Image
      ↓
    Stem Conv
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
    Global Average Pool
      ↓
    Fully Connected Layers
      ↓
    Predicted lesion diameter
    """

    def __init__(self, channels=32, hidden=256):
        super().__init__()

        self.stem = nn.Sequential(
            nn.Conv2d(3, channels, 3, padding=1),
            nn.ReLU(),
        )

        self.layer1 = ResidualBlock(channels, channels)
        self.down1 = nn.MaxPool2d(2)

        self.layer2 = ResidualBlock(channels, channels * 2)
        self.down2 = nn.MaxPool2d(2)

        self.layer3 = ResidualBlock(channels * 2, channels * 4)

        self.pool = nn.AdaptiveAvgPool2d(1)

        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(channels * 4, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x):
        x = self.stem(x)

        x = self.layer1(x)
        x = self.down1(x)

        x = self.layer2(x)
        x = self.down2(x)

        x = self.layer3(x)

        x = self.pool(x)
        x = self.head(x)

        return x


# %%
train_df = pd.read_csv("train-metadata.csv")

gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
train_idx, test_idx = next(gss.split(train_df, groups=train_df["patient_id"]))

train_val_df = train_df.iloc[train_idx]
test_df = train_df.iloc[test_idx]

# %%
gss2 = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)

train_idx2, val_idx2 = next(gss2.split(train_val_df, groups=train_val_df["patient_id"]))

train_df_final = train_val_df.iloc[train_idx2]
val_df_final = train_val_df.iloc[val_idx2]

target_scaler = StandardScaler()
target_scaler.fit(train_df_final[["clin_size_long_diam_mm"]].values)

joblib.dump(target_scaler, "target_scaler.pkl")
HDF5_PATH = "train-image.hdf5"
train_ds = ISICDataset(train_df_final, HDF5_PATH, target_scaler)

val_ds = ISICDataset(val_df_final, HDF5_PATH, target_scaler)

test_ds = ISICDataset(test_df, HDF5_PATH, target_scaler)

test_loader = DataLoader(
    test_ds,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=num_workers,
    pin_memory=True,
)

# %%

study.optimize(objetivo, n_trials=30, show_progress_bar=True)
print("Best MAE:", study.best_value)
print("Best Params:", study.best_params)
best = study.best_params

model = SmallResNet(channels=best["channels"], hidden=best["hidden"]).to(device)

optimizer = torch.optim.AdamW(
    model.parameters(), lr=best["lr"], weight_decay=best["weight_decay"]
)

criterion = nn.SmoothL1Loss(beta=0.5)

train_loader = DataLoader(
    train_ds,
    batch_size=best["batch_size"],
    shuffle=True,
    num_workers=num_workers,
    pin_memory=True,
    persistent_workers=True,
)

val_loader = DataLoader(
    val_ds,
    batch_size=best["batch_size"],
    shuffle=False,
    num_workers=num_workers,
    pin_memory=True,
    persistent_workers=True,
)

best_val_mae = float("inf")
epochs_without_improvement = 0

for epoch in range(EPOCHS):
    model.train()

    train_bar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{EPOCHS}", leave=False)

    for imgs, labels in train_bar:
        imgs = imgs.to(device)
        labels = labels.to(device).view(-1, 1)

        preds = model(imgs)

        loss = criterion(preds, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        train_bar.set_postfix(loss=f"{loss.item():.4f}")

    model.eval()

    val_maes = []

    with torch.no_grad():
        for imgs, labels in val_loader:
            imgs = imgs.to(device)
            labels = labels.to(device).view(-1, 1)

            preds = model(imgs)

            preds_real = target_scaler.inverse_transform(preds.cpu().numpy())

            labels_real = target_scaler.inverse_transform(labels.cpu().numpy())

            val_maes.append(np.mean(np.abs(preds_real - labels_real)))

    val_mae = np.mean(val_maes)

    print(f"Epoch {epoch + 1} | Val MAE = {val_mae:.4f}")

    if val_mae < best_val_mae:
        best_val_mae = val_mae
        epochs_without_improvement = 0

        torch.save(model.state_dict(), os.path.join(MODELS_DIR, "best_model.pth"))
    else:
        epochs_without_improvement += 1

    if epochs_without_improvement >= PATIENCE:
        print(f"Early stopping na época {epoch + 1}")
        break


# %%
model.load_state_dict(
    torch.load(
        os.path.join(MODELS_DIR, "best_model.pth"),
        map_location=device,
    )
)
model.eval()

test_losses_real = []

with torch.no_grad():
    for imgs, labels in test_loader:
        imgs = imgs.to(device)
        labels = labels.to(device).view(-1, 1)

        preds = model(imgs)

        # Revertendo a escala para milímetros
        preds_real = target_scaler.inverse_transform(preds.cpu().numpy())

        labels_real = target_scaler.inverse_transform(labels.cpu().numpy())

        loss_mm = np.mean(np.abs(preds_real - labels_real))

        test_losses_real.append(loss_mm.item())

test_mae = np.mean(test_losses_real)
print(f"Test MAE = {test_mae:.4f} mm")


with open("final_results.txt", "w") as f:
    f.write(f"Best Optuna MAE: {study.best_value}\n")
    f.write(f"Best Params: {study.best_params}\n")
    f.write(f"Test MAE: {test_mae:.4f}\n")

with open("best_params.json", "w") as f:
    json.dump(study.best_params, f, indent=4)
