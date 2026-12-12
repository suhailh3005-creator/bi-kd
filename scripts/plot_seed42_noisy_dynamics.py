#!/usr/bin/env python3
import csv
from pathlib import Path

import matplotlib.pyplot as plt


repo_root = Path(__file__).resolve().parents[1]
runs_dir = repo_root / "runs" / "cifar10_bi_kd"
output_dir = runs_dir


def read_rows(condition, last_epoch):
    path = runs_dir / f"{condition}_seed42" / "metrics.csv"
    with path.open(newline="", encoding="utf-8") as metrics_file:
        rows = list(csv.DictReader(metrics_file))
    return [row for row in rows if row["epoch"].isdigit() and 1 <= int(row["epoch"]) <= last_epoch]


standard = read_rows("noisy_standard", 12)
filtered = read_rows("noisy_filtered", 19)

standard_epochs = [int(row["epoch"]) for row in standard]
filtered_epochs = [int(row["epoch"]) for row in filtered]
standard_vit = [float(row["val_acc_vit"]) for row in standard]
filtered_vit = [float(row["val_acc_vit"]) for row in filtered]
standard_retention = [float(row["filter_retention_noisy"]) for row in standard]
filtered_retention = [float(row["filter_retention_noisy"]) for row in filtered]

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
})

fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(12, 4.8), layout="constrained")

ax_a.plot(standard_epochs, standard_vit, marker="o", linewidth=2.2, markersize=4,
          color="#1f77b4", label="Noisy + Standard")
ax_a.plot(filtered_epochs, filtered_vit, marker="o", linewidth=2.2, markersize=4,
          color="#d62728", label="Noisy + Filtered")
ax_a.set_title("A. ViT-Tiny Validation Accuracy")
ax_a.set_xlabel("Epoch")
ax_a.set_ylabel("Validation accuracy (%)")
ax_a.set_xlim(1, 19)
ax_a.set_xticks(list(range(1, 20)))
ax_a.set_ylim(89.5, 97.5)
ax_a.grid(alpha=0.25)
ax_a.legend(loc="lower left", frameon=True)
peak_epoch = filtered_epochs[max(range(len(filtered_vit)), key=filtered_vit.__getitem__)]
peak_value = max(filtered_vit)
ax_a.scatter([peak_epoch], [peak_value], s=65, color="#d62728", zorder=4)
ax_a.annotate(f"Filtered peak: {peak_value:.2f}% (Ep {peak_epoch})",
              xy=(peak_epoch, peak_value), xytext=(peak_epoch - 5.8, peak_value - 1.0),
              arrowprops={"arrowstyle": "->", "color": "#d62728", "lw": 1},
              fontsize=9, color="#8b1a1a")

ax_b.plot(standard_epochs, standard_retention, marker="o", linewidth=2.2, markersize=4,
          color="#1f77b4", label="Noisy + Standard")
ax_b.plot(filtered_epochs, filtered_retention, marker="o", linewidth=2.2, markersize=4,
          color="#d62728", label="Noisy + Filtered")
ax_b.set_title("B. Noisy-Sample Filter Retention")
ax_b.set_xlabel("Epoch")
ax_b.set_ylabel("Retained noisy samples (%)")
ax_b.set_xlim(1, 19)
ax_b.set_xticks(list(range(1, 20)))
ax_b.set_ylim(0, 38)
ax_b.grid(alpha=0.25)
ax_b.legend(loc="upper left", frameon=True)
filtered_ep19 = filtered_retention[-1]
ax_b.scatter([19], [filtered_ep19], s=65, color="#d62728", zorder=4)
ax_b.annotate(f"Filtered Ep 19: {filtered_ep19:.1f}%",
              xy=(19, filtered_ep19), xytext=(14.5, filtered_ep19 - 6),
              arrowprops={"arrowstyle": "->", "color": "#d62728", "lw": 1},
              fontsize=9, color="#8b1a1a")

fig.suptitle("Seed 42: Continuous Pre-Resume Dynamics on 20% Noisy CIFAR-10", fontsize=15, fontweight="bold")

png_path = output_dir / "seed42_noisy_dynamics_epochs1-12_vs_epochs1-19.png"
pdf_path = output_dir / "seed42_noisy_dynamics_epochs1-12_vs_epochs1-19.pdf"
fig.savefig(png_path, dpi=220, bbox_inches="tight")
fig.savefig(pdf_path, bbox_inches="tight")
print(png_path)
print(pdf_path)
