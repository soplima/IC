import cv2
import h5py
import numpy as np
import torch
from torch.utils.data import Dataset
import config

"""
    Custom PyTorch dataset.

    Responsibilities:
    - Read image metadata from a dataframe.
    - Load compressed image bytes from HDF5.
    - Decode JPEG/PNG bytes into RGB images.
    - Resize images.
    - Normalize image pixels.
    - Scale regression target using training-set statistics.
    """


class ISICDataset(Dataset):
    def __init__(self, df, target_scaler, augment=False, sample_weights=None):
        self.df = df.reset_index(drop=True)
        self.hdf5_path = config.HDF5_PATH

        self.target_mean = target_scaler.mean_[0]
        self.target_scale = target_scaler.scale_[0]
        self.hdf5 = None
        self.augment = augment

        if sample_weights is not None:
            self.sample_weights = np.asarray(sample_weights, dtype=np.float32)
        else:
            # val/test não precisam de peso: usa 1.0 (neutro)
            self.sample_weights = np.ones(len(self.df), dtype=np.float32)

    def __del__(self):
        if self.hdf5 is not None:
            self.hdf5.close()

    def __len__(self):
        return len(self.df)

    def augment_rare_image(self, image):
        """
        Data augmentation for rare large lesions.
        Input: RGB image as numpy array
        """

        if np.random.rand() < 0.5:
            image = cv2.flip(image, 1)

        if np.random.rand() < 0.3:
            image = cv2.flip(image, 0)

        if np.random.rand() < 0.5:
            angle = np.random.uniform(-5, 5)

            h, w = image.shape[:2]

            matrix = cv2.getRotationMatrix2D(
                (w // 2, h // 2),
                angle,
                1.0,
            )

            image = cv2.warpAffine(
                image,
                matrix,
                (w, h),
            )
        if np.random.rand() < 0.5:
            alpha = np.random.uniform(0.97, 1.03)  # contraste
            beta = np.random.uniform(-5, 5)  # brilho

            image = cv2.convertScaleAbs(
                image,
                alpha=alpha,
                beta=beta,
            )

        return image

    def __getitem__(self, idx):
        if self.hdf5 is None:
            self.hdf5 = h5py.File(self.hdf5_path, "r")

        row = self.df.iloc[idx]
        img_id = row["isic_id"]
        img_bytes = self.hdf5[img_id][()]

        image = np.frombuffer(img_bytes, np.uint8)
        image = cv2.imdecode(image, cv2.IMREAD_COLOR)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        is_augmented = row.get("is_augmented", False)

        if self.augment and is_augmented:
            image = self.augment_rare_image(image)

        image = cv2.resize(image, config.IMG_SIZE)

        image = torch.tensor(image, dtype=torch.float32).permute(2, 0, 1) / 255.0
        image = (image - config.MEAN) / config.STD

        # label_raw = row["clin_size_long_diam_mm"]
        # label_log = np.log1p(label_raw)
        # label_scaled = (label_log - self.target_mean) / self.target_scale
        label_raw = row["clin_size_long_diam_mm"]
        label_scaled = (label_raw - self.target_mean) / self.target_scale

        label = torch.tensor(label_scaled, dtype=torch.float32)

        weight = torch.tensor(self.sample_weights[idx], dtype=torch.float32)

        return image, label, weight, img_id
