import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = (
    Path.home()
    / "OneDrive/Documents/Masters Projects/DIP/Pulmonary_CT_Project"
)
out = root / "Results/final_comparison"
out.mkdir(parents=True, exist_ok=True)

def read(relative):
    with (root / relative).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

validation = read("Results/three_seed_validation/per_run_metrics.csv")
heldout = read("Results/heldout_cases/per_seed_metrics.csv")
methods = ["baseline", "lung_context", "lung_distance"]
labels = ["CT", "CT + reference lung", "CT + lung + distance"]
colors = ["tab:blue", "tab:orange", "tab:green"]

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
table = []

for ax, rows, column, title in [
    (axes[0], validation, "validation_case_mean_dice", "Validation"),
    (axes[1], heldout, "heldout_case_mean_dice", "Held-out cases")
]:
    for index, method in enumerate(methods):
        selected = sorted(
            [r for r in rows if r["method"] == method],
            key=lambda r: int(r["seed"])
        )
        if [int(r["seed"]) for r in selected] != [42, 43, 44]:
            raise RuntimeError(f"Unexpected seeds for {method}")
        values = np.array([float(r[column]) for r in selected])
        mean, sd = values.mean(), values.std(ddof=1)

        ax.errorbar(
            index, mean, yerr=sd, fmt="o", color=colors[index],
            capsize=6, markersize=9
        )
        ax.scatter(
            index + np.array([-0.09, 0, 0.09]), values,
            color=colors[index], alpha=0.65, s=25
        )
        table.append({
            "evaluation": title,
            "method": method,
            "seed42": values[0],
            "seed43": values[1],
            "seed44": values[2],
            "mean_dice": mean,
            "sample_sd_across_seeds": sd
        })

    ax.set_title(title)
    ax.set_xticks(range(3), labels, rotation=15, ha="right")
    ax.set_ylabel("Mean volumetric Dice on resized grid")
    ax.set_ylim(0, 1)
    ax.grid(axis="y", alpha=0.25)

fig.suptitle("COVID infection segmentation: three training seeds")
fig.text(
    0.5, 0.015,
    "Six training, two validation, two held-out cases. "
    "Error bars: sample SD across seeds, not patient uncertainty.",
    ha="center", fontsize=8
)
fig.tight_layout(rect=[0, 0.08, 1, 0.93])
fig.savefig(out / "validation_heldout_comparison.png", dpi=300)
fig.savefig(out / "validation_heldout_comparison.pdf")
plt.close(fig)

with (out / "results_table.csv").open(
    "w", newline="", encoding="utf-8"
) as f:
    writer = csv.DictWriter(f, fieldnames=list(table[0]))
    writer.writeheader()
    writer.writerows(table)

print("Saved PNG, PDF, and results_table.csv to:", out)
