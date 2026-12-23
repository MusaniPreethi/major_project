"""Re-create the training curves of the paper (Figures 7, 8, 10, 11):
precision, recall, mAP@50 and mAP@50-95 against epoch.

Usage:
    python plot_curves.py                                  # runs/detect/drowsy_v8s
    python plot_curves.py runs/detect/drowsy_v8s2
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

run = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("runs/detect/drowsy_v8s")
df = pd.read_csv(run / "results.csv")
df.columns = [c.strip() for c in df.columns]

items = [
    ("metrics/precision(B)", "Precision during training", "precision_curve.png"),
    ("metrics/recall(B)", "Recall during training", "recall_curve.png"),
    ("metrics/mAP50(B)", "mAP@50 during training", "map50_curve.png"),
    ("metrics/mAP50-95(B)", "mAP@50-95 during training", "map50_95_curve.png"),
]
for col, title, fname in items:
    plt.figure(figsize=(8, 4))
    plt.plot(df["epoch"], df[col], marker="o", markersize=3)
    plt.title(title)
    plt.xlabel("Epoch")
    plt.ylabel(col.split("/")[1])
    plt.grid(True, alpha=0.4)
    plt.tight_layout()
    plt.savefig(run / fname, dpi=150)
    plt.close()
    print(f"saved {run / fname}   (final value: {df[col].iloc[-1]:.3f})")
