import json
import logging
import gc

import joblib
import numpy as np
import optuna
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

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


def objetivo(trial, train_ds, val_ds, target_scaler):
    """
    Optuna objective function.

    For each trial:
    1. Sample a set of hyperparameters.
    2. Train for SEARCH_EPOCHS epochs.
    3. Evaluate on validation set.
    4. Return the best validation MAE.
    """

    train_loader = None
    val_loader = None
    model = None
    optimizer = None
    criterion = None

    try:
        lr = trial.suggest_float("lr", 1e-4, 8e-4, log=True)
        channels = trial.suggest_categorical("channels", [32])
        hidden = trial.suggest_categorical("hidden", [256])
        dropout = trial.suggest_float(
            "dropout",
            0.0,
            0.4,
        )
        activation = trial.suggest_categorical("activation", ["relu", "gelu", "silu"])
        batch_size = trial.suggest_categorical("batch_size", [64])
        weight_decay = trial.suggest_float(
            "weight_decay",
            5e-4,
            5e-3,
            log=True,
        )

        train_loader = DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            num_workers=config.NUM_WORKERS,
            pin_memory=True,
        )

        val_loader = DataLoader(
            val_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=config.NUM_WORKERS,
            pin_memory=True,
        )

        model = SmallResNet(
            channels=channels,
            hidden=hidden,
            activation=activation,
            dropout=dropout,
        ).to(config.DEVICE)

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=lr,
            weight_decay=weight_decay,
        )

        criterion = nn.SmoothL1Loss(beta=0.5)

        best_val = float("inf")

        for epoch in range(config.SEARCH_EPOCHS):
            model.train()

            for imgs, labels, _ in train_loader:
                imgs = imgs.to(config.DEVICE, non_blocking=True)
                labels = labels.to(config.DEVICE, non_blocking=True).view(-1, 1)

                optimizer.zero_grad(set_to_none=True)

                preds = model(imgs)
                loss = criterion(preds, labels)

                loss.backward()
                optimizer.step()

            model.eval()

            val_maes = []

            with torch.no_grad():
                for imgs, labels, _ in val_loader:
                    imgs = imgs.to(config.DEVICE, non_blocking=True)
                    labels = labels.to(config.DEVICE, non_blocking=True).view(-1, 1)

                    preds = model(imgs)

                    preds_real = target_scaler.inverse_transform(preds.cpu().numpy())
                    labels_real = target_scaler.inverse_transform(labels.cpu().numpy())

                    mae = np.mean(np.abs(preds_real - labels_real))
                    val_maes.append(mae)

            val_mae = np.mean(val_maes)
            best_val = min(best_val, val_mae)

            trial.report(val_mae, epoch)

            if trial.should_prune():
                raise optuna.TrialPruned()

        return best_val

    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        gc.collect()
        raise optuna.TrialPruned()

    finally:
        del train_loader
        del val_loader
        del optimizer
        del criterion
        del model

        gc.collect()
        torch.cuda.empty_cache()


def main():
    log(f"Iniciando busca de hiperparâmetros no dispositivo: {config.DEVICE}")

    # ------------------------------------------------------------------
    # Dataset
    # ------------------------------------------------------------------

    train_df = pd.read_csv(config.METADATA_PATH)

    gss = GroupShuffleSplit(
        n_splits=1,
        test_size=0.2,
        random_state=42,
    )

    train_idx, test_idx = next(gss.split(train_df, groups=train_df["patient_id"]))

    train_val_df = train_df.iloc[train_idx]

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

    joblib.dump(target_scaler, "target_scaler.pkl")

    train_ds = ISICDataset(train_df_final, target_scaler)
    val_ds = ISICDataset(val_df_final, target_scaler)

    # ------------------------------------------------------------------
    # Optuna
    # ------------------------------------------------------------------

    study = optuna.create_study(
        study_name="isic_regression",
        storage="sqlite:///optuna.db",
        load_if_exists=True,
        direction="minimize",
        pruner=optuna.pruners.MedianPruner(
            n_startup_trials=20,
            n_warmup_steps=5,
        ),
    )

    log("Iniciando busca de hiperparâmetros...")

    study.optimize(
        lambda trial: objetivo(
            trial,
            train_ds,
            val_ds,
            target_scaler,
        ),
        n_trials=1_000_000,
        show_progress_bar=True,
        gc_after_trial=True,
    )

    log(f"Best MAE: {study.best_value}")
    log(f"Best Params: {study.best_params}")

    with open("best_params.json", "w") as f:
        json.dump(study.best_params, f, indent=4)


if __name__ == "__main__":
    import matplotlib

    matplotlib.use("Agg")
    main()
