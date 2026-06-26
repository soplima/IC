import os
import json
import joblib
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupShuffleSplit
from tqdm import tqdm
import optuna
import logging

# importacao modulos locais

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
    channels = trial.suggest_categorical("channels", [16, 32, 64, 128])
    # Hidden layer size in regression head.
    hidden = trial.suggest_categorical("hidden", [128, 256, 512])
    # Number of samples processed per gradient step.
    batch_size = trial.suggest_categorical("batch_size", [32, 64, 128, 256])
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
    ).to(config.DEVICE)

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

    for epoch in range(config.SEARCH_EPOCHS):
        model.train()

        for imgs, labels in train_loader:
            imgs = imgs.to(config.DEVICE)
            labels = labels.to(config.DEVICE).view(-1, 1)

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
                imgs = imgs.to(config.DEVICE)
                labels = labels.to(config.DEVICE).view(-1, 1)

                preds = model(imgs)

                preds_real = target_scaler.inverse_transform(preds.cpu().numpy())

                labels_real = target_scaler.inverse_transform(labels.cpu().numpy())

                mae = np.mean(np.abs(preds_real - labels_real))

                val_maes.append(mae)

        val_mae = np.mean(val_maes)

        best_val = min(best_val, val_mae)

        trial.report(val_mae, epoch)

        if trial.should_prune():
            del train_loader, val_loader, optimizer, criterion, model
            torch.cuda.empty_cache()
            import gc

            gc.collect()
            raise optuna.TrialPruned()

    del train_loader, val_loader, optimizer, criterion, model
    torch.cuda.empty_cache()
    import gc

    gc.collect()  # força o garbage collector do Python
    return best_val


def main():
    log(f"Iniciando Pipeline no dispositivo: {config.DEVICE}")

    # 1. Preparação de Dados e Splits por Paciente
    train_df = pd.read_csv(config.METADATA_PATH)

    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, test_idx = next(gss.split(train_df, groups=train_df["patient_id"]))
    train_val_df = train_df.iloc[train_idx]
    test_df = train_df.iloc[test_idx]

    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx2, val_idx2 = next(
        gss2.split(train_val_df, groups=train_val_df["patient_id"])
    )
    train_df_final = train_val_df.iloc[train_idx2]
    val_df_final = train_val_df.iloc[val_idx2]

    # Target Scaler
    target_scaler = StandardScaler()
    target_scaler.fit(train_df_final[["clin_size_long_diam_mm"]].values)
    joblib.dump(target_scaler, "target_scaler.pkl")

    # Datasets
    train_ds = ISICDataset(train_df_final, target_scaler)
    val_ds = ISICDataset(val_df_final, target_scaler)
    test_ds = ISICDataset(test_df, target_scaler)

    # 2. Execução da Otimização de Hiperparâmetros
    study = optuna.create_study(
        study_name="isic_regression",
        storage="sqlite:///optuna.db",
        load_if_exists=True,
        direction="minimize",
        pruner=optuna.pruners.MedianPruner(),
    )

    log("Iniciando busca de hiperparâmetros com Optuna...")
    study.optimize(
        lambda trial: objetivo(trial, train_ds, val_ds, target_scaler),
        n_trials=30,
        show_progress_bar=True,
        catch=(torch.cuda.OutOfMemoryError, RuntimeError),
        gc_after_trial=True,
    )

    best = study.best_params
    log(f"Melhores parâmetros encontrados: {best}")

    # 3. Treinamento Final com os Melhores Parâmetros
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

    model = SmallResNet(channels=best["channels"], hidden=best["hidden"]).to(
        config.DEVICE
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=best["lr"], weight_decay=best["weight_decay"]
    )
    criterion = nn.SmoothL1Loss(beta=0.5)

    best_val_mae = float("inf")
    epochs_without_improvement = 0

    log("Iniciando treinamento do modelo final...")
    for epoch in range(config.EPOCHS):
        model.train()
        train_bar = tqdm(
            train_loader, desc=f"Epoch {epoch + 1}/{config.EPOCHS}", leave=False
        )
        for imgs, labels in train_bar:
            imgs, labels = imgs.to(config.DEVICE), labels.to(config.DEVICE).view(-1, 1)

            preds = model(imgs)
            loss = criterion(preds, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_bar.set_postfix(loss=f"{loss.item():.4f}")

        # Avaliação de Validação
        model.eval()
        val_maes = []
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs, labels = (
                    imgs.to(config.DEVICE),
                    labels.to(config.DEVICE).view(-1, 1),
                )
                preds = model(imgs)
                preds_real = target_scaler.inverse_transform(preds.cpu().numpy())
                labels_real = target_scaler.inverse_transform(labels.cpu().numpy())
                val_maes.append(np.mean(np.abs(preds_real - labels_real)))

        val_mae = np.mean(val_maes)

        if val_mae < best_val_mae:
            best_val_mae = val_mae
            epochs_without_improvement = 0
            torch.save(
                model.state_dict(), os.path.join(config.MODELS_DIR, "best_model.pth")
            )
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= config.PATIENCE:
            log(f"Early stopping at epoch {epoch + 1}")
            break

    # 4. Avaliação Final no Conjunto de Teste
    test_loader = DataLoader(
        test_ds,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=config.NUM_WORKERS,
        pin_memory=True,
    )
    model.load_state_dict(
        torch.load(
            os.path.join(config.MODELS_DIR, "best_model.pth"),
            map_location=config.DEVICE,
        )
    )
    model.eval()

    test_losses_real = []
    with torch.no_grad():
        for imgs, labels in test_loader:
            imgs, labels = imgs.to(config.DEVICE), labels.to(config.DEVICE).view(-1, 1)
            preds = model(imgs)
            preds_real = target_scaler.inverse_transform(preds.cpu().numpy())
            labels_real = target_scaler.inverse_transform(labels.cpu().numpy())
            test_losses_real.append(np.mean(np.abs(preds_real - labels_real)))

    test_mae = np.mean(test_losses_real)
    log(f"Test MAE Final = {test_mae:.4f} mm")

    # Salvar Resultados
    with open("final_results.txt", "w") as f:
        f.write(f"Best Optuna MAE: {study.best_value}\n")
        f.write(f"Best Params: {study.best_params}\n")
        f.write(f"Test MAE: {test_mae:.4f}\n")

    with open("best_params.json", "w") as f:
        json.dump(study.best_params, f, indent=4)


if __name__ == "__main__":
    # Garante o uso do backend Agg para o matplotlib caso use gráficos no pipeline futuramente
    import matplotlib

    matplotlib.use("Agg")
    main()
