import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("../train-metadata.csv")

sizes = df["clin_size_long_diam_mm"].dropna()

print(sizes.describe())

plt.figure(figsize=(10, 6))
plt.hist(sizes, bins=50, edgecolor="black")

plt.title("Distribuição do tamanho das lesões")
plt.xlabel("Diâmetro máximo da lesão (mm)")
plt.ylabel("Número de lesões")

plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()
