import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn import svm
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, recall_score, f1_score
from sklearn.model_selection import GridSearchCV
from sklearn.model_selection import GroupShuffleSplit
from sklearn.model_selection import StratifiedGroupKFold

train_df = pd.read_csv("../train-metadata.csv")
test_metadata = pd.read_csv("../test-metadata.csv")
train_df = train_df.dropna(subset=["target"]).reset_index(drop=True)

cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)

# Split: treino + teste
gss = GroupShuffleSplit(
    n_splits=1,
    test_size=0.2,
    random_state=42,
)

train_idx, test_idx = next(
    gss.split(
        train_df,
        groups=train_df["patient_id"],
    )
)

train_val_df = train_df.iloc[train_idx]
test_df = train_df.iloc[test_idx]

# split: treino / validacao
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
val_df = train_val_df.iloc[val_idx2].copy()

# Features
FEATURES = [
    "clin_size_long_diam_mm",
    "tbp_lv_areaMM2",
    "tbp_lv_minorAxisMM",
    "tbp_lv_radial_color_std_max",
    "tbp_lv_color_std_mean",
]

TARGET = "target"

# Separate features and target
X_train = train_df_final[FEATURES]
y_train = train_df_final[TARGET]

X_val = val_df[FEATURES]
y_val = val_df[TARGET]

X_test = test_df[FEATURES]
y_test = test_df[TARGET]

# Estrutura do Pipeline

svm_model = Pipeline(
    [
        ("imputer", SimpleImputer(strategy="median")),  # Substitui pela mediana
        (
            "scaler",
            StandardScaler(),
        ),  # Padroniza os dados, deixando média 0 e desvio padrão 1
        # O Standar Scaler transforma as features para terem media aproximadamente 0 e desvio
        # padrao aproximadamente 1. Como o SVM e sensivel a escala dos atributos, precisa que
        # a distribuicao dos dados seja normal.
        ("svm", svm.SVC(kernel="rbf", C=1, class_weight="balanced")),
        # Como existem 99,9% dos valores negativos e apenas 0,1% dos valores positivos (classificados
        # como maligos, que e justamente a classe que desejamos prever), usamos o balanceamento
        # inversamente proporcional a proporcao
    ]
)
# Grid de Parametros
param_grid = [
    {"svm__C": [0.1, 1, 10, 100, 1000], "svm__gamma": [2e-1, 2e-2, "auto", "scale"]},
]

grid_search = GridSearchCV(
    estimator=svm_model,
    param_grid=param_grid,
    cv=cv,
    scoring="recall",
    n_jobs=-1,
    verbose=2,
)

grid_search.fit(X_train, y_train)
melhores_parametros = grid_search.best_params_

print("\n===== RESULTADO DO GRID SEARCH =====")
print("Melhores parâmetros:", melhores_parametros)
print("Melhor Recall médio:", grid_search.best_score_)

svm_model.set_params(
    svm__C=melhores_parametros["svm__C"], svm__gamma=melhores_parametros["svm__gamma"]
)

svm_model.fit(X_train, y_train)


# Matriz de precisao que permite observar valores reais x valores previstos pelo modelo, o que
# permite visualizar corretamente acertos e erros. A estrutura geralmente e 2x2 para problemas
# binarios.
# |                 | Previsto Positivo | Previsto Negativo |
# |-----------------|-------------------|-------------------|
# | **Real Positivo** | Verdadeiro Positivo (VP) | Falso Negativo (FN) |
# | **Real Negativo** | Falso Positivo (FP) | Verdadeiro Negativo (VN) |

# Avaliacao no teste
y_pred = svm_model.predict(X_test)
# Avaliacao na validacao
y_val_pred = svm_model.predict(X_val)


# Implemetacao da metrica recall. Calcula a proporcao entre verdadeiros positivos
# e a soma entre verdadeiros positivos e falsos negativos. Representa a capacidade
# do modelo de encontrar todos os positivos reais.
# Recall = \frac{TP}{TP + FN}
# -> Recall proximo de 1 - O modelo captura quase todos os positivos
# -> Recall proximo de 0 - O modelo perde muitos positivos


# F1 score e calculado computando a media harmonica entre a precisao e o recall. A formula e:
# \[
# F_1 = 2 \times \frac{\text{precision} \times \text{recall}}{\text{precision} + \text{recall}}
# \]
# Usado para medir a performance do modelo de classificacao. Combina a precisao e o recall
# em um unico valor e e especialmente util quando o dataset tem dados desbalanceados. Quanto
# maior o F1 score, maior a performance do modelo.

# Matrizes de confusao
matriz_val = confusion_matrix(y_val, y_val_pred)
matriz_test = confusion_matrix(y_test, y_pred)

# Criacao do DataFrame com as metricas
resultados = pd.DataFrame(
    {
        "Conjunto": ["Validacao", "Teste"],
        "Recall": [
            recall_score(y_val, y_val_pred, zero_division=0),
            recall_score(y_test, y_pred, zero_division=0),
        ],
        "F1-Score": [
            f1_score(y_val, y_val_pred, zero_division=0),
            f1_score(y_test, y_pred, zero_division=0),
        ],
        "Matriz de Confusao - Validacao": [str(matriz_val.tolist()), ""],
        "Matriz de Confusao - Teste": ["", str(matriz_test.tolist())],
    }
)

# Impressão dos resultados
print("\n===== RESULTADOS DO MODELO SVM =====")
print("Melhores hiperparâmetros:", melhores_parametros)
print("Melhor Recall do GridSearch:", grid_search.best_score_)
print("\n", resultados)

# Salvando os resultados
resultados.to_csv("resultados_svm_dados_dataset.csv", index=False)
