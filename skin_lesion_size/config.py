import os
import torch


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# Caminhos
HDF5_PATH = os.path.join(BASE_DIR, "train-image.hdf5")
METADATA_PATH = os.path.join(BASE_DIR, "train-metadata.csv")
MODELS_DIR = os.path.join(BASE_DIR, "models")

os.makedirs(MODELS_DIR, exist_ok=True)

# Configuracao de processamento da Imagem
IMG_SIZE = (139, 139)
MEAN = torch.tensor([0.69545362, 0.51893698, 0.41532722], dtype=torch.float32).view(
    3, 1, 1
)
STD = torch.tensor([0.14249375, 0.13443020, 0.12528705], dtype=torch.float32).view(
    3, 1, 1
)

# Parametros Globais de treino
BATCH_SIZE = 256
SEARCH_EPOCHS = 10
PATIENCE = 20
EPOCHS = 500

# Hardware
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NUM_WORKERS = min(4, os.cpu_count() or 1)
TARGET_COL = os.environ.get("TARGET_COL", "tbp_lv_radial_color_std_max")
