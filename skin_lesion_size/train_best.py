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
from scipy.stats import entropy, gaussian_kde
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import config
from dataset import ISICDataset
from models import SmallResNet

logging.basicConfig(
    filename="training.log",
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

RESULTS_DIR = os.path.join("results", f"{config.TARGET_COL}_baseline")
os.makedirs(RESULTS_DIR, exist_ok=True)


def log(msg):
    print(msg)
    logging.info(msg)


def compute_kld(real_values, pred_values, bins=30, value_range=None):
    """
    KLD(P_pred || Q_real): quanto a distribuição das predições
    diverge da distribuição real de treino.
    """
    if value_range is None:
        value_range = (
            min(np.min(real_values), np.min(pred_values)),
            max(np.max(real_values), np.max(pred_values)),
        )
    real_hist, edges = np.histogram(
        real_values, bins=bins, range=value_range, density=False
    )
    pred_hist, _ = np.histogram(pred_values, bins=edges, density=False)
    eps = 1e-8
    p_real = real_hist / real_hist.sum() + eps
    p_pred = pred_hist / pred_hist.sum() + eps
    p_real = p_real / p_real.sum()
    p_pred = p_pred / p_pred.sum()
    kld = entropy(p_pred, p_real)
    return kld


class LogCoshLoss(nn.Module):
    """
    Log-Cosh Loss: log(cosh(pred - target))
    Suave em todo ponto (diferente do Huber/SmoothL1, que tem uma
    quebra em beta), quadrática perto de zero e ~linear para erros
    grandes (robusta a outliers).
    """

    def __init__(self, reduction="none"):
        super().__init__()
        self.reduction = reduction

    def forward(self, pred, target):
        diff = pred - target
        # log(cosh(x)) = x + softplus(-2x) - log(2)  (forma numericamente estável)
        loss = diff + nn.functional.softplus(-2.0 * diff) - np.log(2.0)

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss  # "none"


def compute_density_weights(values, alpha=1.0, min_weight=0.2, max_weight=5.0):
    """
    Peso inversamente proporcional à densidade (KDE) do valor-alvo.
    """
    kde = gaussian_kde(values)
    density = kde(values)
    weights = 1.0 / np.power(density, alpha)
    weights = weights / weights.mean()
    weights = np.clip(weights, min_weight, max_weight)
    return weights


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
    train_df = train_df.dropna(subset=[config.TARGET_COL]).reset_index(drop=True)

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

    train_df_final = train_val_df.iloc[train_idx2].copy()

    bins = [0, 2, 4, 6, 8, 10, 15, 20, float("inf")]
    labels = [0, 1, 2, 3, 4, 5, 6, 7]

    train_df_final["size_bin"] = pd.cut(
        train_df_final[config.TARGET_COL],
        bins=bins,
        labels=labels,
        include_lowest=True,
    ).astype(int)

    val_df_final = train_val_df.iloc[val_idx2]

    # dataset original - Scalar
    target_scaler = StandardScaler()
    # log_targets = np.log1p(train_df_final[[config.TARGET_COL]].values)
    # target_scaler.fit(log_targets)
    target_scaler.fit(train_df_final[[config.TARGET_COL]].values)

    # 1. Calcule o alvo de 10% do maior bin
    counts = train_df_final["size_bin"].value_counts().sort_index()
    target = int(0.10 * counts.max())

    log(f"Maior bin: {counts.max()} imagens")
    log(f"Alvo para oversampling (10%): {target} imagens")

    augmented_dfs = []

    for bin_id in counts.index:
        subset = train_df_final[train_df_final["size_bin"] == bin_id].copy()

        # Marca que as originais NÃO são sintetizadas/duplicadas
        subset["is_augmented"] = False
        augmented_dfs.append(subset)

        # Se o bin tiver menos do que os 10% da meta, gera a diferença em duplicatas
        if len(subset) < target:
            n_extra = target - len(subset)

            extra = subset.sample(
                n=n_extra,
                replace=True,
                random_state=42,
            ).copy()

            # Marca que ESTAS linhas especificamente são duplicadas (precisam de transformação)
            extra["is_augmented"] = True
            augmented_dfs.append(extra)

    train_df_final = pd.concat(augmented_dfs, ignore_index=True)

    # log("Distribuição após oversampling:")
    # log(train_df_final["size_bin"].value_counts().sort_index().to_string())

    # Pesos por densidade, calculados sobre a distribuição já com oversampling, em escala log
    # train_weights = compute_density_weights(
    #     np.log1p(train_df_final[config.TARGET_COL].values)
    # )
    # train_weights = compute_density_weights(
    #     train_df_final[config.TARGET_COL].values
    # )  # DESATIVADO: sem log

    # train_ds = ISICDataset(
    #     train_df_final, target_scaler, augment=True, sample_weights=train_weights
    # )
    train_ds = ISICDataset(train_df_final, target_scaler, augment=True)
    val_ds = ISICDataset(val_df_final, target_scaler, augment=False)
    test_ds = ISICDataset(test_df, target_scaler, augment=False)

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

    criterion = nn.SmoothL1Loss(beta=0.5, reduction="none")
    # criterion = LogCoshLoss(reduction="none")

    best_val_mae = float("inf")
    epochs_without_improvement = 0
    train_losses = []
    val_maes_history = []

    log("Iniciando treinamento final...")

    for epoch in range(config.EPOCHS):
        model.train()

        epoch_train_maes = []

        train_bar = tqdm(
            train_loader,
            desc=f"Epoch {epoch + 1}/{config.EPOCHS}",
            leave=False,
        )

        for imgs, labels, weights, _ in train_bar:
            imgs = imgs.to(config.DEVICE)
            labels = labels.to(config.DEVICE).view(-1, 1)
            weights = weights.to(config.DEVICE).view(-1, 1)

            preds = model(imgs)
            loss_per_sample = criterion(preds, labels)
            loss = (loss_per_sample * weights).mean()

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            with torch.no_grad():
                # preds_real = np.expm1(
                #     target_scaler.inverse_transform(preds.cpu().numpy())
                # )
                # labels_real = np.expm1(
                #     target_scaler.inverse_transform(labels.cpu().numpy())
                # )
                preds_real = target_scaler.inverse_transform(preds.cpu().numpy())
                labels_real = target_scaler.inverse_transform(labels.cpu().numpy())
                mae_train = np.mean(np.abs(preds_real - labels_real))
                epoch_train_maes.append(mae_train)

            train_bar.set_postfix(loss=f"{loss.item():.4f}")

        train_losses.append(np.mean(epoch_train_maes))

        model.eval()

        val_maes = []

        with torch.no_grad():
            for imgs, labels, _, _ in val_loader:
                imgs = imgs.to(config.DEVICE)
                labels = labels.to(config.DEVICE).view(-1, 1)

                preds = model(imgs)

                # preds_real = np.expm1(
                #     target_scaler.inverse_transform(preds.cpu().numpy())
                # )
                # labels_real = np.expm1(
                #     target_scaler.inverse_transform(labels.cpu().numpy())
                # )
                preds_real = target_scaler.inverse_transform(preds.cpu().numpy())
                labels_real = target_scaler.inverse_transform(labels.cpu().numpy())
                mae = np.mean(np.abs(preds_real - labels_real))

                val_maes.append(mae)

        val_mae = np.mean(val_maes)
        val_maes_history.append(val_mae)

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
        batch_size=best["batch_size"],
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

    test_preds = []
    test_labels = []
    test_ids = []
    test_maes = []

    with torch.no_grad():
        for imgs, labels, _, ids in test_loader:
            imgs = imgs.to(config.DEVICE)
            labels = labels.to(config.DEVICE).view(-1, 1)
            test_ids.extend(ids)

            preds = model(imgs)

            # preds_real = np.expm1(target_scaler.inverse_transform(preds.cpu().numpy()))
            # labels_real = np.expm1(
            #     target_scaler.inverse_transform(labels.cpu().numpy())
            # )
            preds_real = target_scaler.inverse_transform(preds.cpu().numpy())
            labels_real = target_scaler.inverse_transform(labels.cpu().numpy())
            test_preds.extend(preds_real.flatten())
            test_labels.extend(labels_real.flatten())

            mae = np.mean(np.abs(preds_real - labels_real))

            test_maes.append(mae)

    test_mae = np.mean(test_maes)

    real_train_distribution = train_val_df.iloc[train_idx2][config.TARGET_COL].values
    kld_value = compute_kld(real_train_distribution, np.array(test_preds))
    log(f"KLD (predições vs distribuição real de treino): {kld_value:.6f}")

    plt.figure(figsize=(8, 5))

    plt.plot(
        range(1, len(train_losses) + 1),
        train_losses,
        label="Train MAE",
    )

    plt.plot(
        range(1, len(val_maes_history) + 1),
        val_maes_history,
        label="Validation MAE",
    )

    plt.xlabel("Epoch")
    plt.ylabel("MAE (mm)")
    plt.title("Learning Curve")
    plt.legend()

    try:
        plt.savefig(
            os.path.join(RESULTS_DIR, "learning_curve.png"),
            dpi=300,
            bbox_inches="tight",
        )
    except Exception as e:
        print(f"Erro ao salvar learning_curve.png: {e}")
    finally:
        plt.close()

    plt.figure(figsize=(8, 5))
    # Mesmo intervalo para real e predito
    min_value = min(np.min(test_labels), np.min(test_preds))
    max_value = max(np.max(test_labels), np.max(test_preds))

    bin_edges = np.linspace(min_value, max_value, 31)  # 30 bins

    plt.hist(
        test_labels,
        bins=bin_edges,
        alpha=0.5,
        label="Real",
    )

    plt.hist(
        test_preds,
        bins=bin_edges,
        alpha=0.5,
        label="Predicted",
    )

    plt.xlabel("Lesion diameter (mm)")
    plt.ylabel("Frequency")
    plt.title("Prediction Distribution")

    plt.legend()

    plt.savefig(
        os.path.join(
            RESULTS_DIR,
            "prediction_histogram.png",
        ),
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    log(f"Test MAE Final = {test_mae:.4f} mm")

    with open(os.path.join(RESULTS_DIR, "final_results.txt"), "w") as f:
        f.write(f"Best Optuna MAE: {study.best_value}\n")
        f.write(f"Best Params: {study.best_params}\n")
        f.write(f"Validation MAE: {best_val_mae:.4f}\n")
        f.write(f"Test MAE: {test_mae:.4f}\n")
        f.write(f"KLD (pred vs real train dist): {kld_value:.6f}\n")

    with open(os.path.join(RESULTS_DIR, "best_params.json"), "w") as f:
        json.dump(study.best_params, f, indent=4)

    results_df = pd.DataFrame(
        {
            "isic_id": test_ids,
            "real": test_labels,
            "predicted": test_preds,
        }
    )

    results_df["error"] = abs(results_df["predicted"] - results_df["real"])

    results_df["signed_error"] = results_df["predicted"] - results_df["real"]

    results_df["relative_error"] = (results_df["error"] / results_df["real"]) * 100

    bins = [0, 2, 4, 6, 8, 10, 15, 20, float("inf")]
    labels = [
        "0-2",
        "2-4",
        "4-6",
        "6-8",
        "8-10",
        "10-15",
        "15-20",
        "20+",
    ]

    results_df["size_bin"] = pd.cut(
        results_df["real"],
        bins=bins,
        labels=labels,
        include_lowest=True,
    )

    bin_results = (
        results_df.groupby("size_bin", observed=True)
        .agg(
            samples=("real", "count"),
            mae=("error", "mean"),
            std=("error", "std"),
            median_error=("error", "median"),
            max_error=("error", "max"),
            mean_relative_error=("relative_error", "mean"),
        )
        .reset_index()
    )

    bin_results.to_csv(
        os.path.join(
            RESULTS_DIR,
            "mae_per_size_bin.csv",
        ),
        index=False,
    )

    # === CÓDIGO NOVO (Plota em Porcentagem %) ===
    plt.figure(figsize=(8, 5))

    bars = plt.bar(
        bin_results["size_bin"].astype(str),
        bin_results["mean_relative_error"],
    )

    for bar in bars:
        height = bar.get_height()
        plt.text(
            bar.get_x() + bar.get_width() / 2.0,
            height + 1.0,
            f"{height:.1f}%",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    plt.xlabel("Lesion diameter bin (mm)")
    plt.ylabel("Mean Relative Error (%)")
    plt.title("Relative MAE (%) by Lesion Size Bin")

    max_val = bin_results["mean_relative_error"].max()
    plt.ylim(0, max_val * 1.15)

    plt.grid(axis="y", alpha=0.3)

    plt.savefig(
        os.path.join(
            RESULTS_DIR,
            "mae_per_size_bin.png",
        ),
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    results_df.sort_values("error").head(10).to_csv(
        os.path.join(
            RESULTS_DIR,
            "best_10_predictions.csv",
        ),
        index=False,
    )
    results_df.sort_values(
        "error",
        ascending=False,
    ).head(10).to_csv(
        os.path.join(
            RESULTS_DIR,
            "worst_10_predictions.csv",
        ),
        index=False,
    )

    predicted_large_real_small = (
        results_df[results_df["signed_error"] > 0]
        .sort_values(
            "signed_error",
            ascending=False,
        )
        .head(5)
    )

    predicted_large_real_small.to_csv(
        os.path.join(
            RESULTS_DIR,
            "predicted_large_real_small.csv",
        ),
        index=False,
    )

    predicted_small_real_large = (
        results_df[results_df["signed_error"] < 0]
        .sort_values(
            "signed_error",
        )
        .head(5)
    )

    predicted_small_real_large.to_csv(
        os.path.join(
            RESULTS_DIR,
            "predicted_small_real_large.csv",
        ),
        index=False,
    )


if __name__ == "__main__":
    import matplotlib

    matplotlib.use("Agg")
    main()
