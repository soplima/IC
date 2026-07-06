import cv2
import h5py
import pandas as pd
import numpy as np
import config

df = pd.read_csv(config.METADATA_PATH)

h5 = h5py.File(config.HDF5_PATH, "r")

pixels_per_mm = []

for i in range(1000):
    row = df.iloc[i]

    img_bytes = h5[row["isic_id"]][()]
    img = np.frombuffer(img_bytes, np.uint8)
    img = cv2.imdecode(img, cv2.IMREAD_COLOR)

    h, w = img.shape[:2]

    lesion_mm = row["clin_size_long_diam_mm"]

    pixels_per_mm.append(max(w, h) / lesion_mm)

print("Pixels per mm:")
print("min:", np.min(pixels_per_mm))
print("max:", np.max(pixels_per_mm))
print("mean:", np.mean(pixels_per_mm))
