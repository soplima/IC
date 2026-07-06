import os
import json
import logging

import joblib
import numpy as np
import optuna
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader
from tqdm import tqdm

import config
from dataset import ISICDataset
from models import SmallResNet

logging.basicConfig(
    filename="training.log",
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)


def log(msg):
    print(msg)
    logging.info(msg)


def main():
    log(f"Iniciando treinamento final no dispositivo: {config.DEVICE}")

    study = optuna.load_study(
        study_name="isic_regression",
        storage="sqlite:///optuna.db",
    )

    best = study.best_params

    log(f"Melhores parâmetros encontrados: {best}")
    log(f"Melhor MAE de validação: {study.best_value:.6f}")

    train_df = pd.read_csv(config.METADATA_PATH)

    gss = GroupShuffleSplit(
        n_splits=1,
        test_size=0.2,
        random_state=42,
    )

    train_idx, test_idx = next(gss.split(train_df, groups=train_df["patient_id"]))

    train_val_df = train_df.iloc[train_idx]
    test_df = train_df.iloc[test_idx]

    gss2 = GroupShuffleSplit(
        n_splits=1,
        test_size=0.2,
        random_state=42,
    )

    train_idx2, val_idx2 = next(
        gss2.split(
            train_val_df,
            groups=train_val_df["patient_id"],
        )
    )

    train_df_final = train_val_df.iloc[train_idx2]
    val_df_final = train_val_df.iloc[val_idx2]

    target_scaler = StandardScaler()
    target_scaler.fit(train_df_final[["clin_size_long_diam_mm"]].values)

    if os.path.exists("target_scaler.pkl"):
        target_scaler = joblib.load("target_scaler.pkl")
    else:
        joblib.dump(target_scaler, "target_scaler.pkl")

    train_ds = ISICDataset(train_df_final, target_scaler)
    val_ds = ISICDataset(val_df_final, target_scaler)
    test_ds = ISICDataset(test_df, target_scaler)

    train_loader = DataLoader(
        train_ds,
        batch_size=best["batch_size"],
        shuffle=True,
        num_workers=config.NUM_WORKERS,
        pin_memory=True,
        persistent_workers=True,
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=best["batch_size"],
        shuffle=False,
        num_workers=config.NUM_WORKERS,
        pin_memory=True,
        persistent_workers=True,
    )

    model = SmallResNet(
        channels=best["channels"],
        hidden=best["hidden"],
        activation=best["activation"],
        dropout=best["dropout"],
    ).to(config.DEVICE)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=best["lr"],
        weight_decay=best["weight_decay"],
    )

    criterion = nn.SmoothL1Loss(beta=0.5)

    best_val_mae = float("inf")
    epochs_without_improvement = 0

    log("Iniciando treinamento final...")

    for epoch in range(config.EPOCHS):
        model.train()

        train_bar = tqdm(
            train_loader,
            desc=f"Epoch {epoch + 1}/{config.EPOCHS}",
            leave=False,
        )

        for imgs, labels in train_bar:
            imgs = imgs.to(config.DEVICE)
            labels = labels.to(config.DEVICE).view(-1, 1)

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
                imgs = imgs.to(config.DEVICE)
                labels = labels.to(config.DEVICE).view(-1, 1)

                preds = model(imgs)

                preds_real = target_scaler.inverse_transform(preds.cpu().numpy())

                labels_real = target_scaler.inverse_transform(labels.cpu().numpy())

                mae = np.mean(np.abs(preds_real - labels_real))

                val_maes.append(mae)

        val_mae = np.mean(val_maes)

        log(f"Epoch {epoch + 1}: Validation MAE = {val_mae:.4f} mm")

        if val_mae < best_val_mae:
            best_val_mae = val_mae
            epochs_without_improvement = 0

            torch.save(
                model.state_dict(),
                os.path.join(
                    config.MODELS_DIR,
                    "best_model.pth",
                ),
            )

        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= config.PATIENCE:
            log(f"Early stopping na época {epoch + 1}")

            break

    test_loader = DataLoader(
        test_ds,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=config.NUM_WORKERS,
        pin_memory=True,
    )

    model.load_state_dict(
        torch.load(
            os.path.join(
                config.MODELS_DIR,
                "best_model.pth",
            ),
            map_location=config.DEVICE,
        )
    )

    model.eval()

    test_maes = []

    with torch.no_grad():
        for imgs, labels in test_loader:
            imgs = imgs.to(config.DEVICE)
            labels = labels.to(config.DEVICE).view(-1, 1)

            preds = model(imgs)

            preds_real = target_scaler.inverse_transform(preds.cpu().numpy())

            labels_real = target_scaler.inverse_transform(labels.cpu().numpy())

            mae = np.mean(np.abs(preds_real - labels_real))

            test_maes.append(mae)

    test_mae = np.mean(test_maes)

    log(f"Test MAE Final = {test_mae:.4f} mm")

    with open("final_results.txt", "w") as f:
        f.write(f"Best Optuna MAE: {study.best_value}\n")
        f.write(f"Best Params: {study.best_params}\n")
        f.write(f"Validation MAE: {best_val_mae:.4f}\n")
        f.write(f"Test MAE: {test_mae:.4f}\n")

    with open("best_params.json", "w") as f:
        json.dump(study.best_params, f, indent=4)


if __name__ == "__main__":
    import matplotlib

    matplotlib.use("Agg")
    main()
