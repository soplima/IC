# %%
import os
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


def log(msg):
    print(msg)
    logging.info(msg)


# %%
BATCH_SIZE = 256
EPOCHS = 500
LR = 1e-3
PATIENCE = 25
MIN_DELTA = 0.0
MODELS_DIR = "models"
os.makedirs(MODELS_DIR, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
num_workers = min(4, os.cpu_count() or 1)


hdf5 = h5py.File("train-image.hdf5", "r")


# %%
class ISICDataset(Dataset):
    def __init__(self, df, hdf5_file, target_scaler, transform=None):
        self.df = df.reset_index(drop=True)
        self.hdf5 = hdf5_file
        self.transform = transform
        self.target_scaler = target_scaler

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        img_id = row["isic_id"]
        img_bytes = self.hdf5[img_id][()]

        # converter bytes -> numpy array
        image = np.frombuffer(img_bytes, np.uint8)

        # decodificar imagem
        image = cv2.imdecode(image, cv2.IMREAD_COLOR)
        image = cv2.resize(image, (139, 139))

        # converter para tensor
        image = torch.tensor(image, dtype=torch.float32).permute(2, 0, 1) / 255.0

        label_raw = row["clin_size_long_diam_mm"]

        label_scaled = self.target_scaler.transform([[label_raw]])[0][0]

        label = torch.tensor(label_scaled, dtype=torch.float32)

        return image, label


# %%
train_df = pd.read_csv("train-metadata.csv")

gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)

train_idx, test_idx = next(gss.split(train_df, groups=train_df["patient_id"]))

train_val_df = train_df.iloc[train_idx]
test_df = train_df.iloc[test_idx]

cancer_patients = train_val_df[train_val_df["target"] == 1]["patient_id"].unique()
non_cancer_patients = train_val_df[train_val_df["target"] == 0]["patient_id"].unique()

rng = np.random.default_rng(42)

selected_non_cancer = rng.choice(
    non_cancer_patients, size=len(cancer_patients), replace=False
)

selected_patients = np.concatenate([cancer_patients, selected_non_cancer])

balanced_df = train_val_df[train_val_df["patient_id"].isin(selected_patients)]

gss = GroupShuffleSplit(n_splits=1, test_size=0.125, random_state=42)

train_idx, val_idx = next(gss.split(balanced_df, groups=balanced_df["patient_id"]))

train_df = balanced_df.iloc[train_idx]
val_df = balanced_df.iloc[val_idx]

target_scaler = StandardScaler()

train_targets = train_df[["clin_size_long_diam_mm"]].values

target_scaler.fit(train_targets)
joblib.dump(target_scaler, "target_scaler.pkl")

# %%
train_ds = ISICDataset(train_df, hdf5, target_scaler)

val_ds = ISICDataset(val_df, hdf5, target_scaler)

test_ds = ISICDataset(test_df, hdf5, target_scaler)

train_loader = DataLoader(
    train_ds,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=num_workers,
    pin_memory=True,
)

val_loader = DataLoader(
    val_ds,
    batch_size=BATCH_SIZE,
    num_workers=num_workers,
    pin_memory=True,
)

test_loader = DataLoader(
    test_ds,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=num_workers,
    pin_memory=True,
)

# %%


class ResidualBlock(nn.Module):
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
    def __init__(self):
        super().__init__()

        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.ReLU(),
        )

        self.layer1 = ResidualBlock(32, 32)
        self.down1 = nn.MaxPool2d(2)

        self.layer2 = ResidualBlock(32, 64)
        self.down2 = nn.MaxPool2d(2)

        self.layer3 = ResidualBlock(64, 128)

        self.pool = nn.AdaptiveAvgPool2d(1)

        self.head = nn.Sequential(
            nn.Flatten(), nn.Linear(128, 256), nn.ReLU(), nn.Linear(256, 1)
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
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = SmallResNet().to(device)

criterion = nn.L1Loss()
optimizer = torch.optim.Adam(model.parameters(), lr=LR)
# %%
best_val_mae = float("inf")
best_epoch = 0
best_train_mae = float("inf")
no_improve_epochs = 0

train_losses = []
val_losses = []

for epoch in range(EPOCHS):
    model.train()
    epoch_train_losses_for_metrics = []

    loop = tqdm(train_loader, desc=f"Epoch {epoch + 1}")

    for imgs, labels in loop:
        imgs = imgs.to(device)
        labels = labels.to(device).view(-1, 1)  # Labels padronizados com StandardScaler

        preds = model(imgs)  # Predição em escala padronizada
        loss = criterion(preds, labels)  # Loss no espaço padronizado (z-score)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # Para exibir a métrica real em milímetros no tqdm:
        preds_real = target_scaler.inverse_transform(preds.detach().cpu().numpy())

        labels_real = target_scaler.inverse_transform(labels.detach().cpu().numpy())

        mae_real_mm = np.mean(np.abs(preds_real - labels_real))

        epoch_train_losses_for_metrics.append(mae_real_mm)
        loop.set_postfix(mae_mm=f"{mae_real_mm:.4f}")

    train_mean = np.mean(epoch_train_losses_for_metrics)
    train_std = np.std(epoch_train_losses_for_metrics)
    train_losses.append(train_mean)

    model.eval()
    epoch_val_losses_for_metrics = []

    with torch.no_grad():
        for imgs, labels in val_loader:
            imgs = imgs.to(device)
            labels = labels.to(device).view(-1, 1)

            preds = model(imgs)

            # Convertendo de volta para milímetros para avaliar o desempenho real
            preds_real = target_scaler.inverse_transform(preds.cpu().numpy())

            labels_real = target_scaler.inverse_transform(labels.cpu().numpy())

            mae_real_mm = np.mean(np.abs(preds_real - labels_real))

            epoch_val_losses_for_metrics.append(mae_real_mm)

    val_mean = np.mean(epoch_val_losses_for_metrics)
    val_losses.append(val_mean)

    torch.save(
        model.state_dict(),
        os.path.join(MODELS_DIR, f"model_epoch_{epoch + 1}.pth"),
    )

    if val_mean < best_val_mae - MIN_DELTA:
        best_val_mae = val_mean
        best_epoch = epoch + 1
        best_train_mae = train_mean

        torch.save(model.state_dict(), os.path.join(MODELS_DIR, "best_model.pth"))

        no_improve_epochs = 0
        log(f"\nNew best model: epoch {best_epoch} | val MAE {best_val_mae:.4f}\n")

    else:
        no_improve_epochs += 1

    log(
        f"Epoch {epoch + 1} | "
        f"Train MAE: {train_mean:.4f} | "
        f"Val MAE: {val_mean:.4f} | "
        f"Train STD: {train_std:.4f}"
    )

    if no_improve_epochs >= PATIENCE:
        log(f"\nEarly stopping at epoch {epoch + 1}")
        break


epochs = range(1, len(train_losses) + 1)

plt.plot(epochs, train_losses, label="Train MAE")
plt.plot(epochs, val_losses, label="Val MAE")

plt.xlabel("Epoch")
plt.ylabel("MAE")
plt.title("Learning Curve")
plt.legend()

plt.savefig("validation_curve.png", dpi=300, bbox_inches="tight")
plt.close()

# %%
# SAVE METRICS
metrics_df = pd.DataFrame(
    {
        "epoch": range(1, len(train_losses) + 1),
        "train_mae": train_losses,
        "val_mae": val_losses,
    }
)

metrics_df.to_csv("metrics.csv", index=False)

# %%
# BEST METRICS
best_metrics = pd.DataFrame(
    {
        "best_epoch": [best_epoch],
        "best_train_mae": [best_train_mae],
        "best_val_mae": [best_val_mae],
    }
)

best_metrics.to_csv("best_metrics.csv", index=False)

# %%
# TEST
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

print("\nFINAL RESULTS (IN MM)")
print("Best Epoch:", best_epoch)
print("Best Val MAE:", best_val_mae)
print("Test MAE:", test_mae)
# %%
# ==========================================
# HISTOGRAMA DAS PREDIÇÕES NO TESTE
# ==========================================


def evaluate_and_collect(loader):
    preds_accumulator = []
    labels_accumulator = []
    losses_real = []

    with torch.no_grad():
        for imgs, labels in loader:
            imgs = imgs.to(device)
            labels = labels.to(device).view(-1, 1)

            preds = model(imgs)

            preds_real = target_scaler.inverse_transform(preds.cpu().numpy()).flatten()
            labels_real = target_scaler.inverse_transform(
                labels.cpu().numpy()
            ).flatten()

            preds_accumulator.extend(preds_real)
            labels_accumulator.extend(labels_real)
            losses_real.append(np.mean(np.abs(preds_real - labels_real)))

    return preds_accumulator, labels_accumulator, np.mean(losses_real)


# 1. Run evaluation on Test Set
test_preds, test_labels, test_mae = evaluate_and_collect(test_loader)

print("\nFINAL RESULTS (IN MM)")
print("Best Epoch:", best_epoch)
print("Best Val MAE:", best_val_mae)
print("Test MAE:", test_mae)

# 2. Run evaluation on Train Set for comparisons
train_preds, train_labels, _ = evaluate_and_collect(train_loader)


# Reusable plot routine
def save_histogram(true_sizes, predicted_sizes, output_filename, title_text):
    plt.figure(figsize=(10, 6))
    plt.hist(true_sizes, bins=40, alpha=0.5, label="True sizes")
    plt.hist(predicted_sizes, bins=40, alpha=0.5, label="Predicted sizes")
    plt.xlabel("Lesion size (mm)")
    plt.ylabel("Count")
    plt.title(title_text)
    plt.legend()
    plt.savefig(output_filename, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved {output_filename}")


# Automatically generate both plots right here
save_histogram(
    test_labels,
    test_preds,
    "test_prediction_histogram.png",
    "Test Set: True vs Predicted Distribution",
)
save_histogram(
    train_labels,
    train_preds,
    "train_prediction_histogram.png",
    "Train Set: True vs Predicted Distribution",
)

hdf5.close()
