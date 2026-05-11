# %%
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
test_df = pd.read_csv("test-metadata.csv")

train_val_df, test_df = train_test_split(train_df, test_size=0.2, random_state=42)

train_df, val_df = train_test_split(train_val_df, test_size=0.125, random_state=42)

# %%
train_ds = ISICDataset(train_df, hdf5)
val_ds = ISICDataset(val_df, hdf5)

train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
val_loader = DataLoader(val_ds, batch_size=32)


# %%
class CNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )

        self.regressor = nn.Sequential(
            nn.Flatten(), nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.regressor(x)
        return x


# %%
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = CNN().to(device)

criterion = nn.L1Loss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
# %%
train_losses = []
val_losses = []

for epoch in range(10):
    model.train()
    epoch_train_losses = []

    loop = tqdm(train_loader, desc=f"Epoch {epoch + 1}")

    for imgs, labels in loop:
        imgs, labels = imgs.to(device), labels.to(device).view(-1, 1)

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
            imgs, labels = imgs.to(device), labels.to(device).view(-1, 1)

            preds = model(imgs)
            loss = criterion(preds, labels)

            epoch_val_losses.append(loss.item())

    val_mean = np.mean(epoch_val_losses)
    val_losses.append(val_mean)

    print(
        f"Epoch {epoch + 1} | "
        f"Train MAE: {train_mean:.4f} | "
        f"Val MAE: {val_mean:.4f} | "
        f"Train STD: {train_std:.4f}"
    )
# %%

epochs = range(1, len(train_losses) + 1)

plt.plot(epochs, train_losses, label="Train MAE", color="black")
plt.plot(epochs, val_losses, label="Val MAE", color="red")

plt.xlabel("Epoch")
plt.ylabel("MAE")
plt.title("Learning Curve")
plt.legend()
plt.show()

# %%
test_ds = ISICDataset(test_df, hdf5)
test_loader = DataLoader(test_ds, batch_size=32)

model.eval()
test_losses = []

with torch.no_grad():
    for imgs, labels in test_loader:
        imgs, labels = imgs.to(device), labels.to(device).view(-1, 1)

        preds = model(imgs)
        loss = criterion(preds, labels)

        test_losses.append(loss.item())

test_mae = np.mean(test_losses)
print(f"Test MAE: {test_mae:.4f}")
