import csv
import hashlib
import json
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "Results"
METHODS = ("baseline", "lung_context", "lung_distance")
LABELS = ("CT", "CT + lung", "CT + lung + distance")
COLORS = ("#2878B5", "#E99025", "#398E3D")
CASES = {"coronacases_007", "coronacases_008"}
SEEDS = (42, 43, 44)


def load_results(prefix, conditions):
    candidates = sorted(
        p for p in RESULTS.glob(prefix + "*")
        if p.is_dir() and (p / "per_case_metrics.csv").is_file()
    )
    if not candidates:
        raise FileNotFoundError(f"No completed results found: {prefix}")
    folder = candidates[-1]
    path = folder / "per_case_metrics.csv"
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))

    expected = {
        (method, condition, seed, case)
        for method in METHODS
        for condition in conditions
        for seed in SEEDS
        for case in CASES
    }
    actual = [
        (r["method"], r.get("condition", "reference"),
         int(r["seed"]), r["case"])
        for r in rows
    ]
    if len(actual) != len(set(actual)) or set(actual) != expected:
        raise RuntimeError(f"Incomplete or duplicate result groups: {folder}")
    return path, rows


containment_path, containment = load_results(
    "validation_containment_", ("reference",)
)
joint_conditions = ("reference", "eroded_1voxel", "dilated_1voxel")
joint_path, joint = load_results(
    "validation_mask_robustness_", joint_conditions
)
channel_conditions = (
    "reference", "lung_only_eroded", "lung_only_dilated",
    "distance_only_eroded", "distance_only_dilated",
)
channel_path, channel = load_results(
    "validation_channel_ablation_", channel_conditions
)

OUT = RESULTS / (
    "anatomy_diagnostics_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f")
)
OUT.mkdir(parents=True, exist_ok=False)


def seed_values(rows, method, condition, field):
    values = []
    for seed in SEEDS:
        selected = [
            r for r in rows
            if r["method"] == method
            and r.get("condition", "reference") == condition
            and int(r["seed"]) == seed
        ]
        numbers = [float(r[field]) for r in selected]
        if len(numbers) != 2 or not np.isfinite(numbers).all():
            raise RuntimeError("Invalid metric group")
        values.append(float(np.mean(numbers)))
    return np.asarray(values)


# Confirm the three analyses used the same reference predictions.
for method in METHODS:
    original = seed_values(containment, method, "reference", "raw_dice")
    for rows in (joint, channel):
        observed = seed_values(rows, method, "reference", "dice")
        if not np.allclose(original, observed, atol=1e-10, rtol=0):
            raise RuntimeError("Reference Dice differs between analyses")

summary = []
for experiment, rows, conditions, fields in (
    ("containment", containment, ("reference",),
     ("raw_dice", "clipped_dice", "outside_lung_percent")),
    ("joint_robustness", joint, joint_conditions,
     ("dice", "dice_change_from_reference")),
    ("channel_ablation", channel, channel_conditions,
     ("dice", "dice_change_from_reference")),
):
    for method in METHODS:
        for condition in conditions:
            for field in fields:
                values = seed_values(rows, method, condition, field)
                summary.append({
                    "experiment": experiment,
                    "method": method,
                    "condition": condition,
                    "metric": field,
                    "seed42": values[0],
                    "seed43": values[1],
                    "seed44": values[2],
                    "mean": float(values.mean()),
                    "sample_sd_across_seeds": float(values.std(ddof=1)),
                })

with (OUT / "diagnostic_summary.csv").open(
    "w", newline="", encoding="utf-8"
) as f:
    writer = csv.DictWriter(f, fieldnames=list(summary[0]))
    writer.writeheader()
    writer.writerows(summary)


def save(fig, name, caption):
    fig.text(0.5, 0.02, caption, ha="center", fontsize=9)
    fig.tight_layout(rect=[0, 0.09, 1, 0.94])
    fig.savefig(OUT / f"{name}.png", dpi=220)
    fig.savefig(OUT / f"{name}.pdf")
    plt.close(fig)


# Figure 1: mask clipping control and outside-lung prediction fraction.
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
x = np.arange(3)
for offset, field, label in (
    (-0.15, "raw_dice", "Raw"),
    (0.15, "clipped_dice", "Clipped to reference lung"),
):
    values = [
        seed_values(containment, m, "reference", field) for m in METHODS
    ]
    axes[0].bar(
        x + offset, [v.mean() for v in values], width=0.28,
        yerr=[v.std(ddof=1) for v in values], capsize=4, label=label,
    )
axes[0].set_ylabel("Validation case-mean Dice")
axes[0].set_ylim(0, 1)
axes[0].legend(fontsize=8)

for i, method in enumerate(METHODS):
    values = seed_values(
        containment, method, "reference", "outside_lung_percent"
    )
    axes[1].bar(
        i, values.mean(), yerr=values.std(ddof=1),
        capsize=4, color=COLORS[i],
    )
    axes[1].scatter(
        i + np.linspace(-0.06, 0.06, 3), values,
        color="black", s=20, zorder=3,
    )
axes[1].set_ylabel("Predicted voxels outside reference lung (%)")
for ax in axes:
    ax.set_xticks(x, LABELS)
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)
fig.suptitle("Validation containment and simple lung-clipping control")
save(
    fig, "containment_control",
    "Two validation cases; three seeds. Bars: mean ± seed SD. "
    "Supplied reference lung masks; exploratory analysis.",
)

# Figure 2: joint mask and distance perturbation.
fig, ax = plt.subplots(figsize=(9, 5))
positions = np.arange(3)
for method, label, color in zip(METHODS, LABELS, COLORS):
    values = [
        seed_values(joint, method, condition, "dice")
        for condition in joint_conditions
    ]
    ax.errorbar(
        positions, [v.mean() for v in values],
        yerr=[v.std(ddof=1) for v in values],
        marker="o", capsize=4, label=label, color=color,
    )
ax.set_xticks(positions, ["Reference", "Eroded 1 voxel", "Dilated 1 voxel"])
ax.set_ylabel("Validation case-mean Dice")
ax.set_ylim(0, 1)
ax.grid(alpha=0.2)
ax.legend()
fig.suptitle("Native 3D lung-mask perturbation")
save(
    fig, "joint_mask_robustness",
    "Distance recomputed where used. Six-connected voxel perturbations; "
    "not fixed physical distances. Mean ± seed SD.",
)

# Figure 3: isolated-channel changes in the three-channel model.
conditions = channel_conditions[1:]
labels = ["Lung eroded", "Lung dilated", "Distance eroded", "Distance dilated"]
values = [
    seed_values(
        channel, "lung_distance", condition, "dice_change_from_reference"
    )
    for condition in conditions
]
fig, ax = plt.subplots(figsize=(10, 5))
ax.bar(
    np.arange(4), [v.mean() for v in values],
    yerr=[v.std(ddof=1) for v in values],
    capsize=4, color=["#2878B5"] * 2 + ["#398E3D"] * 2,
)
for i, v in enumerate(values):
    ax.scatter(
        i + np.linspace(-0.06, 0.06, 3), v,
        color="black", s=24, zorder=3,
    )
ax.axhline(0, color="black", linewidth=0.8)
ax.set_xticks(np.arange(4), labels)
ax.set_ylabel("Paired Dice change from unchanged inputs")
ax.grid(axis="y", alpha=0.2)
ax.set_axisbelow(True)
fig.suptitle("Three-channel model: isolated input-channel sensitivity")
save(
    fig, "channel_ablation",
    "Intentionally inconsistent anatomical inputs: diagnostic only. "
    "Points are seed-specific case means; bars show mean ± seed SD.",
)

sources = [containment_path, joint_path, channel_path]
(OUT / "provenance.json").write_text(json.dumps({
    "sources": [
        {
            "path": str(p),
            "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
        }
        for p in sources
    ],
    "reference_scores_agree": True,
    "training_or_inference_performed": False,
    "scope": "COVID validation diagnostics, not trauma validation",
    "uncertainty": "Seed SD is not patient-level uncertainty",
}, indent=2), encoding="utf-8")

print("Reference scores agree across all three analyses.")
print("Saved three figures, each as PNG and PDF.")
print("Saved diagnostic_summary.csv and provenance.json.")
print("Output:", OUT)
