import os
import subprocess
import sys

TARGETS = [
    "tbp_lv_areaMM2",
    "tbp_lv_minorAxisMM",
    "tbp_lv_color_std_mean",
    "tbp_lv_radial_color_std_max",
    "clin_size_long_diam_mm",
]
SUFFIX = "log"
SUMMARY = f"summary_{SUFFIX}.txt"

with open(SUMMARY, "w") as f:
    f.write(f"CONFIGURACAO: {SUFFIX}\n\n")

for t in TARGETS:
    subprocess.run(
        [sys.executable, "train_best.py"],
        env={**os.environ, "TARGET_COL": t},
        check=True,
    )
    path = os.path.join("results", f"{t}_{SUFFIX}", "final_results.txt")
    with open(path) as r, open(SUMMARY, "a") as f:
        f.write(f"=== {t} ===\n")
        f.write(r.read() + "\n")
