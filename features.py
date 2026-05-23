# %%
import os
import pandas as pd
import numpy as np
import torch
import cv2
import h5py
import torch.nn as nn
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
import matplotlib.pyplot as plt

# %%
BATCH_SIZE = 32
EPOCHS = 500
LR = 1e-3
patience = 20

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
num_workers = num_workers = min(4, os.cpu_count() or 1)


hdf5 = h5py.File("train-image.hdf5", "r")


# %%
class ISICDataset(Dataset):
    def __init__(self, df, hdf5_file, transform=None):
        self.df = df.reset_index(drop=True)
        self.hdf5 = hdf5_file
        self.transform = transform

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
        image = cv2.resize(image, (224, 224))

        # converter para tensor
        image = torch.tensor(image, dtype=torch.float32).permute(2, 0, 1) / 255.0

        label = torch.tensor(row["clin_size_long_diam_mm"], dtype=torch.float32)

        return image, label


# %%
train_df = pd.read_csv("train-metadata.csv")

train_val_df, test_df = train_test_split(
    train_df, test_size=0.2, random_state=42, stratify=train_df["target"]
)

cancer_df = train_val_df[train_val_df["target"] == 1]
non_cancer_df = train_val_df[train_val_df["target"] == 0]

remaining = 10000 - len(cancer_df)

non_cancer_sample = non_cancer_df.sample(n=remaining, random_state=42)

train_df = pd.concat([cancer_df, non_cancer_sample]).sample(frac=1, random_state=42)

train_df, val_df = train_test_split(
    train_df, test_size=0.125, random_state=42, stratify=train_df["target"]
)

# %%
train_ds = ISICDataset(train_df, hdf5)
val_ds = ISICDataset(val_df, hdf5)

train_loader = DataLoader(
    train_ds,
    batch_size=32,
    shuffle=True,
    num_workers=num_workers,
    pin_memory=True,
)

val_loader = DataLoader(
    val_ds,
    batch_size=32,
    num_workers=num_workers,
    pin_memory=True,
)

test_loader = DataLoader(
    ISICDataset(test_df, hdf5),
    batch_size=32,
    shuffle=False,
    num_workers=num_workers,
    pin_memory=True,
)


# %%
class CNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )

        self.regressor = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        return self.regressor(self.features(x))


# %%
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = CNN().to(device)

criterion = nn.L1Loss()
optimizer = torch.optim.Adam(model.parameters(), lr=LR)
# %%
best_val_mae = float("inf")
best_epoch = 0
best_train_mae = float("inf")
no_improve_epochs = 0
patience = 20

train_losses = []
val_losses = []

for epoch in range(EPOCHS):
    model.train()
    epoch_train_losses = []

    loop = tqdm(train_loader, desc=f"Epoch {epoch + 1}")

    for imgs, labels in loop:
        imgs = imgs.to(device)
        labels = labels.to(device).view(-1, 1)

        preds = model(imgs)
        loss = criterion(preds, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        epoch_train_losses.append(loss.item())
        loop.set_postfix(mae=loss.item())

    train_mean = np.mean(epoch_train_losses)
    train_std = np.std(epoch_train_losses)
    train_losses.append(train_mean)

    model.eval()
    epoch_val_losses = []

    with torch.no_grad():
        for imgs, labels in val_loader:
            imgs = imgs.to(device)
            labels = labels.to(device).view(-1, 1)

            preds = model(imgs)
            loss = criterion(preds, labels)

            epoch_val_losses.append(loss.item())

    val_mean = np.mean(epoch_val_losses)
    val_losses.append(val_mean)

    torch.save(model.state_dict(), f"model_epoch_{epoch + 1}.pth")

    if val_mean < best_val_mae:
        best_val_mae = val_mean
        best_epoch = epoch + 1
        best_train_mae = train_mean

        torch.save(model.state_dict(), "best_model.pth")

        no_improve_epochs = 0
        print(f"\nNew best model: epoch {best_epoch} | val MAE {best_val_mae:.4f}\n")

    else:
        no_improve_epochs += 1

    print(
        f"Epoch {epoch + 1} | "
        f"Train MAE: {train_mean:.4f} | "
        f"Val MAE: {val_mean:.4f} | "
        f"Train STD: {train_std:.4f}"
    )

    if no_improve_epochs >= patience:
        print(f"\nEarly stopping at epoch {epoch + 1}")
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
model.load_state_dict(torch.load("best_model.pth", map_location=device))
model.eval()

test_losses = []

with torch.no_grad():
    for imgs, labels in test_loader:
        imgs = imgs.to(device)
        labels = labels.to(device).view(-1, 1)

        preds = model(imgs)
        loss = criterion(preds, labels)

        test_losses.append(loss.item())

test_mae = np.mean(test_losses)

print("\nFINAL RESULTS")
print("Best Epoch:", best_epoch)
print("Best Val MAE:", best_val_mae)
print("Test MAE:", test_mae)
# %%
