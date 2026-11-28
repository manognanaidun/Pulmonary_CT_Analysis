from pathlib import Path
import csv
import shutil
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]

SOURCE = ROOT / "Results/automatic_lung_downstream_20261122_141537_781298"

OUT = ROOT / "Final_Deliverables"

for folder in [
    "Figures", "Tables", "Protocols",
    "Code", "Checkpoints", "Documentation"
]:
    (OUT / folder).mkdir(parents=True, exist_ok=True)

with (SOURCE / "per_case_metrics.csv").open(
    encoding="utf-8-sig"
) as f:
    rows = list(csv.DictReader(f))

assert len(rows) == 2

cases = [r["case"].split("_")[-1] for r in rows]

lung = np.array([
    float(r["automatic_lung_dice"]) for r in rows
])

coverage = np.array([
    float(r["reference_infection_covered_by_automatic_lung_percent"])
    for r in rows
])

supplied = np.array([
    float(r["supplied_lung_infection_dice"]) for r in rows
])

automatic = np.array([
    float(r["automatic_lung_infection_dice"]) for r in rows
])

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.linewidth": 0.8
})

fig, axes = plt.subplots(
    1, 3, figsize=(10, 3.4),
    constrained_layout=True
)

x = np.arange(len(cases))
labels = [f"Case {c}" for c in cases]

# Panel A: Automatic lung accuracy
ax = axes[0]
bars = ax.bar(x, lung, width=0.55, color="#3976A8")
ax.bar_label(bars, fmt="%.3f", padding=3)
ax.set_xticks(x, labels)
ax.set_ylim(0, 1.1)
ax.set_ylabel("Lung Dice")
ax.set_title("Automatic lung segmentation")
ax.text(-0.15, 1.08, "A", transform=ax.transAxes,
        fontweight="bold", fontsize=12)

# Panel B: Infection coverage
ax = axes[1]
bars = ax.bar(x, coverage, width=0.55, color="#299D8F")
ax.bar_label(bars, fmt="%.1f%%", padding=3)
ax.set_xticks(x, labels)
ax.set_ylim(0, 110)
ax.set_ylabel("Infection coverage (%)")
ax.set_title("Reference infection coverage")
ax.text(-0.15, 1.08, "B", transform=ax.transAxes,
        fontweight="bold", fontsize=12)

# Panel C: Downstream performance
ax = axes[2]
w = 0.34
b1 = ax.bar(x-w/2, supplied, w,
            label="Supplied lung", color="#3976A8")
b2 = ax.bar(x+w/2, automatic, w,
            label="Automatic lung", color="#D47B42")

ax.bar_label(b1, fmt="%.3f", padding=3, fontsize=8)
ax.bar_label(b2, fmt="%.3f", padding=3, fontsize=8)
ax.set_xticks(x, labels)
ax.set_ylim(0, 1.1)
ax.set_ylabel("Infection Dice")
ax.set_title("Downstream segmentation")
ax.legend(frameon=False, fontsize=8, loc="upper center")
ax.text(-0.15, 1.08, "C", transform=ax.transAxes,
        fontweight="bold", fontsize=12)

fig.savefig(
    OUT / "Figures/automatic_lung_error_propagation.png",
    dpi=600, bbox_inches="tight"
)
fig.savefig(
    OUT / "Figures/automatic_lung_error_propagation.pdf",
    bbox_inches="tight"
)
plt.close(fig)

shutil.copy2(
    SOURCE / "per_case_metrics.csv",
    OUT / "Tables/automatic_lung_metrics.csv"
)

shutil.copy2(
    SOURCE / "summary.json",
    OUT / "Protocols/automatic_lung_summary.json"
)

print("FINAL AUTOMATIC LUNG FIGURE COMPLETE")
print("Mean lung Dice:", lung.mean())
print("Mean supplied-mask infection Dice:", supplied.mean())
print("Mean automatic-mask infection Dice:", automatic.mean())
print("Saved to:", OUT)

