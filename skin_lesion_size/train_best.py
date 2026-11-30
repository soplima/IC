import os
import json
import logging
import joblib
import numpy as np
import optuna
import pandas as pd
import torch
import shutil
import subprocess
import sys
import torch.nn as nn
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader
from tqdm import tqdm
import matplotlib
from scipy.stats import entropy
from scipy.stats import gaussian_kde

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

USE_LOG = True

EXP_NAME = f"{config.TARGET_COL}_log"
RESULTS_DIR = os.path.join("results", EXP_NAME)
MODEL_DIR = os.path.join(RESULTS_DIR, "modelo")
MODEL_PATH = os.path.join(MODEL_DIR, "model.pth")
os.makedirs(MODEL_DIR, exist_ok=True)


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
    a density-based reweighting formulation inspired by DenseWeight
    DenseWeight algorithm (Steininger et al., 2021)
    Peso inversamente proporcional à densidade (KDE) do valor-alvo.
    alpha controla a agressividade (1.0 = inverso direto da densidade).
    Clipa e normaliza para média 1, evitando explosão de gradiente
    em regiões extremamente raras.
    """
    kde = gaussian_kde(values)
    density = kde(values)
    weights = 1.0 / np.power(density, alpha)
    weights = weights / weights.mean()
    weights = np.clip(weights, min_weight, max_weight)
    return weights


PREDICT_PY = """import json
import os
import sys
import cv2
import numpy as np
import torch

from models import SmallResNet

HERE = os.path.dirname(os.path.abspath(__file__))
cfg = json.load(open(os.path.join(HERE, "model_config.json")))
h = cfg["hparams"]

model = SmallResNet(
    channels=h["channels"],
    hidden=h["hidden"],
    activation=h["activation"],
    dropout=h["dropout"],
)
model.load_state_dict(torch.load(os.path.join(HERE, "model.pth"), map_location="cpu"))
model.eval()

MEAN = torch.tensor(cfg["img_mean"]).view(3, 1, 1)
STD = torch.tensor(cfg["img_std"]).view(3, 1, 1)


def predict(path):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, tuple(cfg["img_size"]))
    x = torch.tensor(img, dtype=torch.float32).permute(2, 0, 1) / 255.0
    x = ((x - MEAN) / STD).unsqueeze(0)
    with torch.no_grad():
        z = model(x).item()
    y = z * cfg["scaler_scale"] + cfg["scaler_mean"]
    return float(np.expm1(y)) if cfg["use_log"] else float(y)


if __name__ == "__main__":
    for p in sys.argv[1:]:
        print(p, predict(p))
"""


def save_model_package(
    model_dir,
    target_scaler,
    best,
    best_epoch,
    val_mae,
    test_mae,
    kld_value,
    train_df,
    val_df,
    test_df,
):
    # configuração e pré-processamento
    cfg = {
        "target_col": config.TARGET_COL,
        "use_log": USE_LOG,
        "hparams": {
            k: best[k] for k in ("channels", "hidden", "activation", "dropout")
        },
        "scaler_mean": float(target_scaler.mean_[0]),
        "scaler_scale": float(target_scaler.scale_[0]),
        "img_size": list(config.IMG_SIZE),
        "img_mean": config.MEAN.flatten().tolist(),
        "img_std": config.STD.flatten().tolist(),
        "best_epoch": best_epoch,
        "val_mae": float(val_mae),
        "test_mae": float(test_mae),
        "kld": float(kld_value),
    }
    with open(os.path.join(model_dir, "model_config.json"), "w") as f:
        json.dump(cfg, f, indent=4)

    with open(os.path.join(model_dir, "best_params.json"), "w") as f:
        json.dump(best, f, indent=4)

    joblib.dump(target_scaler, os.path.join(model_dir, "target_scaler.pkl"))

    # splits (pacientes e imagens de cada conjunto)
    for nome, d in [("train", train_df), ("val", val_df), ("test", test_df)]:
        d[["isic_id", "patient_id"]].to_csv(
            os.path.join(model_dir, f"split_{nome}.csv"), index=False
        )

    # código necessário para carregar o modelo
    here = os.path.dirname(os.path.abspath(__file__))
    shutil.copy(os.path.join(here, "models.py"), os.path.join(model_dir, "models.py"))

    with open(os.path.join(model_dir, "predict.py"), "w") as f:
        f.write(PREDICT_PY)

    # ambiente
    try:
        out = subprocess.run(
            [sys.executable, "-m", "pip", "freeze"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        with open(os.path.join(model_dir, "requirements.txt"), "w") as f:
            f.write(out)
    except Exception as e:
        log(f"Não foi possível gerar o requirements.txt: {e}")

    with open(os.path.join(model_dir, "README.txt"), "w") as f:
        f.write(
            f"Modelo: {EXP_NAME}\n"
            f"Alvo: {config.TARGET_COL} | log: {USE_LOG}\n"
            f"Melhor época: {best_epoch} | Val MAE: {val_mae:.4f} | Test MAE: {test_mae:.4f}\n\n"
            "Uso:\n"
            "  pip install -r requirements.txt\n"
            "  python predict.py imagem1.jpg imagem2.jpg\n\n"
            "A saída está na unidade original do alvo.\n"
        )
    log(f"Pacote do modelo salvo em {model_dir}")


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

    train_df_final = train_val_df.iloc[train_idx2]
    val_df_final = train_val_df.iloc[val_idx2]

    target_scaler = StandardScaler()
    log_targets = np.log1p(train_df_final[[config.TARGET_COL]].values)
    target_scaler.fit(log_targets)
    # raw_targets = train_df_final[[config.TARGET_COL]].values
    # target_scaler.fit(raw_targets)

    # Pesos por densidade: calculados sobre a mesma escala usada no fit do scaler
    # train_weights = compute_density_weights(log_targets.flatten())
    # train_weights = compute_density_weights(raw_targets.flatten())

    # train_ds = ISICDataset(train_df_final, target_scaler, sample_weights=train_weights)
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

    criterion = nn.SmoothL1Loss(beta=0.5, reduction="none")
    # criterion = LogCoshLoss(reduction="none")

    best_val_mae = float("inf")
    epochs_without_improvement = 0
    train_losses = []
    val_maes_history = []

    log("Iniciando treinamento final...")
    best_epoch = 0
    for epoch in range(config.EPOCHS):
        model.train()

        epoch_train_losses = []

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
            epoch_train_losses.append(loss.item())

            train_bar.set_postfix(loss=f"{loss.item():.4f}")

        train_losses.append(np.mean(epoch_train_losses))

        model.eval()

        val_maes = []

        with torch.no_grad():
            for imgs, labels, _, _ in val_loader:
                imgs = imgs.to(config.DEVICE)
                labels = labels.to(config.DEVICE).view(-1, 1)

                preds = model(imgs)

                preds_real = np.expm1(
                    target_scaler.inverse_transform(preds.cpu().numpy())
                )  # DESATIVADO: sem log
                labels_real = np.expm1(
                    target_scaler.inverse_transform(labels.cpu().numpy())
                )  # DESATIVADO: sem log
                # preds_real = target_scaler.inverse_transform(preds.cpu().numpy())
                # labels_real = target_scaler.inverse_transform(labels.cpu().numpy())

                mae = np.mean(np.abs(preds_real - labels_real))

                val_maes.append(mae)

        val_mae = np.mean(val_maes)
        val_maes_history.append(val_mae)

        log(f"Epoch {epoch + 1}: Validation MAE = {val_mae:.4f} mm")

        if val_mae < best_val_mae:
            best_val_mae = val_mae
            epochs_without_improvement = 0

            best_epoch = epoch + 1
            torch.save(model.state_dict(), MODEL_PATH)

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

    model.load_state_dict(torch.load(MODEL_PATH, map_location=config.DEVICE))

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

            preds_real = np.expm1(
                target_scaler.inverse_transform(preds.cpu().numpy())
            )  # DESATIVADO: sem log
            labels_real = np.expm1(
                target_scaler.inverse_transform(labels.cpu().numpy())
            )  # DESATIVADO: sem log
            # preds_real = target_scaler.inverse_transform(preds.cpu().numpy())
            # labels_real = target_scaler.inverse_transform(labels.cpu().numpy())

            test_preds.extend(preds_real.flatten())
            test_labels.extend(labels_real.flatten())

            mae = np.mean(np.abs(preds_real - labels_real))

            test_maes.append(mae)

    test_mae = np.mean(test_maes)

    real_train_distribution = train_val_df.iloc[train_idx2][config.TARGET_COL].values
    kld_value = compute_kld(real_train_distribution, np.array(test_preds))
    log(f"KLD (predições vs distribuição real de treino): {kld_value:.6f}")

    save_model_package(
        MODEL_DIR,
        target_scaler,
        best,
        best_epoch,
        best_val_mae,
        test_mae,
        kld_value,
        train_val_df.iloc[train_idx2],
        val_df_final,
        test_df,
    )

    # -------------------------------------------------------
    # Learning Curve
    # -------------------------------------------------------

    plt.figure(figsize=(8, 5))

    plt.plot(
        range(1, len(train_losses) + 1),
        train_losses,
        label="Train Loss",
    )

    plt.plot(
        range(1, len(val_maes_history) + 1),
        val_maes_history,
        label="Validation MAE",
    )

    plt.xlabel("Epoch")
    plt.ylabel("Error")
    plt.title("Learning Curve")
    plt.legend()

    plt.savefig(
        os.path.join(
            RESULTS_DIR,
            "learning_curve.png",
        ),
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    # -------------------------------------------------------
    # Prediction Histogram
    # -------------------------------------------------------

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

    # Criar tabela de resultados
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

    # -------------------------------------------------------
    # MAE por bin
    # -------------------------------------------------------

    # bins = [0, 2, 4, 6, 8, 10, 15, 20, float("inf")]
    # bin_labels = [
    #     "0-2",
    #     "2-4",
    #     "4-6",
    #     "6-8",
    #     "8-10",
    #     "10-15",
    #     "15-20",
    #     ">20",
    # ]

    q = np.quantile(train_df_final[config.TARGET_COL].values, [0, 0.25, 0.5, 0.75, 1.0])
    q[0], q[-1] = -np.inf, np.inf
    bins = list(np.unique(q))
    bin_labels = [f"Q{i + 1}" for i in range(len(bins) - 1)]

    results_df["size_bin"] = pd.cut(
        results_df["real"],
        bins=bins,
        labels=bin_labels,
        include_lowest=True,
    )

    bin_results = (
        results_df.groupby("size_bin", observed=True)
        .agg(
            samples=("error", "count"),
            mae=("error", "mean"),
            std=("error", "std"),
            min_size=("real", "min"),
            max_size=("real", "max"),
            mean_relative_error=("relative_error", "mean"),
        )
        .reset_index()
    )

    print("\nMAE por bin")
    print(bin_results)

    log("\nMAE por bin:")
    log(bin_results.to_string(index=False))

    bin_results.to_csv(
        os.path.join(RESULTS_DIR, "mae_per_bin.csv"),
        index=False,
    )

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

    # 10 melhores previsões (menor erro)
    results_df.sort_values("error").head(10).to_csv(
        os.path.join(
            RESULTS_DIR,
            "best_10_predictions.csv",
        ),
        index=False,
    )

    # 10 piores previsões (maior erro)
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

    # Modelo chutou grande, era pequena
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

    # Modelo chutou pequena, era grande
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
