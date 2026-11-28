from pathlib import Path
from datetime import datetime
import json
import csv
import statistics

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]

PACKAGE = ROOT / "Final_Deliverables" / (
    "Research_Package_20261126_221558"
)

ANATOMICAL = ROOT / "Results" / (
    "final_anatomical_quantification_20261126_221215_030207"
)

SURFACE = ROOT / "Results" / (
    "surface_distance_evaluation_20261126_222336_717074"
)

VISUAL = ROOT / "Results" / (
    "volumetric_visualization_20261126_223841_392719"
)

OUT = ROOT / "Results" / (
    "final_quantitative_analysis_" +
    datetime.now().strftime("%Y%m%d_%H%M%S_%f")
)

OUT.mkdir(parents=True, exist_ok=False)

METHODS = [
    "unet", "supervised", "ssl",
    "anatomy", "proposed"
]

LABELS = [
    "3D U-Net", "Supervised Swin", "SSL Swin",
    "Anatomical Swin", "Proposed"
]

CASES = [
    "coronacases_009",
    "coronacases_010"
]

COLORS = [
    "#3976A8", "#7199BC", "#D47B42",
    "#888888", "#299D8F"
]

def read_csv(path):
    with path.open(
        encoding="utf-8-sig", newline=""
    ) as f:
        return list(csv.DictReader(f))

def read_json(path):
    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )

def save_csv(name, rows):
    with (OUT / name).open(
        "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=list(rows[0])
        )
        writer.writeheader()
        writer.writerows(rows)

def save_figure(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(
            OUT / f"{name}.{ext}",
            dpi=600, bbox_inches="tight"
        )
    plt.close(fig)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42
})

# =========================================
# PART A: Physical volume estimation
# =========================================

audit = read_json(
    VISUAL / "spatial_unit_audit.json"
)

source = read_csv(
    ANATOMICAL / "source_grid_metrics.csv"
)

assert len(source) == 10

voxel_volumes = {}

for case in CASES:

    records = {
        r["image_type"]: r
        for r in audit
        if r["case"] == case
    }

    assert set(records) == {
        "ct", "lung", "infection"
    }

    assert all(
        r["shape_matches_ct"]
        and r["affine_matches_ct"]
        for r in records.values()
    )

    assert records["lung"]["spatial_unit"] == "mm"
    assert records["infection"]["spatial_unit"] == "mm"

    lung_affine = np.asarray(
        records["lung"]["affine"]
    )

    infection_affine = np.asarray(
        records["infection"]["affine"]
    )

    assert np.allclose(
        lung_affine, infection_affine,
        atol=1e-4, rtol=0
    )

    voxel_volumes[case] = float(
        abs(np.linalg.det(
            infection_affine[:3, :3]
        )) / 1000
    )

volume_rows = []

for row in source:

    case = row["case"]
    factor = voxel_volumes[case]

    pred_count = int(row["predicted_voxels"])
    ref_count = int(row["reference_voxels"])

    inside_count = int(row["intralung_voxels"])
    ref_inside = int(row["reference_intralung_voxels"])

    predicted = pred_count * factor
    reference = ref_count * factor

    volume_rows.append({
        "case": case,
        "method": row["method"],
        "voxel_volume_mm3": factor * 1000,
        "reference_volume_ml": reference,
        "predicted_volume_ml": predicted,
        "signed_volume_error_ml":
            predicted - reference,
        "absolute_volume_error_ml":
            abs(predicted - reference),
        "relative_volume_error_percent":
            100 * (predicted-reference) / reference
            if reference else None,
        "reference_intralung_volume_ml":
            ref_inside * factor,
        "predicted_intralung_volume_ml":
            inside_count * factor,
        "outside_lung_volume_ml":
            (pred_count-inside_count) * factor,
        "absolute_intralung_volume_error_ml":
            abs(inside_count-ref_inside) * factor,
        "unit_basis":
            "Matching lung and infection mask headers"
    })

save_csv(
    "physical_volume_estimates.csv",
    volume_rows
)

# =========================================
# PART B: Master numerical results
# =========================================

master = read_csv(
    PACKAGE / "Tables/MASTER_3D_RESULTS.csv"
)

surface = read_csv(
    SURFACE / "aggregate_surface_metrics.csv"
)

combined = []

for row in master:

    method = row["model"]

    boundary = next(
        r for r in surface
        if r["method"] == method
    )

    volumes = [
        r for r in volume_rows
        if r["method"] == method
    ]

    assert len(volumes) == 2

    combined.append({
        **row,
        "mean_hd95_header_units":
            float(boundary["mean_hd95"]),
        "mean_hd100_header_units":
            float(boundary["mean_hd100"]),
        "mean_assd_header_units":
            float(boundary["mean_assd"]),
        "mean_surface_dice_tolerance_2":
            float(boundary["mean_surface_dice_2"]),
        "mean_absolute_volume_error_ml":
            statistics.mean(
                r["absolute_volume_error_ml"]
                for r in volumes
            ),
        "mean_absolute_intralung_volume_error_ml":
            statistics.mean(
                r["absolute_intralung_volume_error_ml"]
                for r in volumes
            ),
        "volume_unit_basis":
            "Annotation-mask metadata; provisional"
    })

save_csv(
    "MASTER_FINAL_3D_RESULTS.csv",
    combined
)

# =========================================
# PART C: Computational efficiency
# =========================================

runs = {
    "unet": (
        "unet3d_baseline_seed42_20261126_193943_513807"
    ),
    "supervised": (
        "swin3d_baseline_seed42_20261126_211721_895382"
    ),
    "ssl": (
        "swin3d_ssl_finetune_seed42_20261126_212400_540213"
    ),
    "anatomy": (
        "swin3d_supervised_anatomy_seed42_20261126_212901_220502"
    ),
    "proposed": (
        "swin3d_ssl_anatomy_seed42_20261126_212622_039642"
    )
}

pretrain = read_json(
    ROOT / "Experiments" /
    "swin3d_mim_inspired_pretrain_seed42_20261126_212108_085803" /
    "summary.json"
)

pretraining_seconds = float(
    pretrain["runtime_seconds"]
)

efficiency = []

for method in METHODS:

    summary = read_json(
        ROOT / "Experiments" /
        runs[method] / "summary.json"
    )

    training = float(
        summary["total_runtime_seconds"]
    )

    ssl_time = (
        pretraining_seconds
        if method in ("ssl", "proposed")
        else 0.0
    )

    efficiency.append({
        "method": method,
        "supervised_training_validation_seconds":
            training,
        "pretraining_pipeline_seconds":
            ssl_time,
        "combined_pipeline_seconds":
            training + ssl_time,
        "supervised_epochs": 5,
        "supervised_optimizer_updates": 600,
        "device": "Laptop CPU"
    })

save_csv(
    "computational_efficiency.csv",
    efficiency
)

# =========================================
# FIGURE 1: Physical lesion volume
# =========================================

fig, axes = plt.subplots(
    1, 2, figsize=(11, 4.5),
    constrained_layout=True
)

for ax, case in zip(axes, CASES):

    selected = [
        next(
            r for r in volume_rows
            if r["case"] == case
            and r["method"] == method
        )
        for method in METHODS
    ]

    reference = selected[0]["reference_volume_ml"]

    values = [reference] + [
        r["predicted_volume_ml"]
        for r in selected
    ]

    bars = ax.bar(
        np.arange(6),
        values,
        color=["#222222"] + COLORS
    )

    ax.axhline(
        reference,
        linestyle="--",
        color="#555555",
        linewidth=1
    )

    ax.bar_label(
        bars, fmt="%.1f",
        padding=3, fontsize=8
    )

    ax.set_xticks(
        np.arange(6),
        ["Reference"] + LABELS,
        rotation=25, ha="right"
    )

    ax.set_ylabel("Estimated lesion volume (mL)")
    ax.set_title(f"Case {case[-3:]}")
    ax.set_ylim(0, max(values)*1.18)

for ax, letter in zip(axes, "AB"):
    ax.text(
        -0.12, 1.05, letter,
        transform=ax.transAxes,
        fontweight="bold", fontsize=13
    )

fig.suptitle(
    "Volume estimates from annotation-mask spatial metadata",
    fontsize=11
)

save_figure(fig, "physical_lesion_volume")

# =========================================
# FIGURE 2: Computational efficiency
# =========================================

fig, axes = plt.subplots(
    1, 2, figsize=(11, 4.5),
    constrained_layout=True
)

x = np.arange(5)

supervised = [
    r["supervised_training_validation_seconds"]
    for r in efficiency
]

ssl_times = [
    r["pretraining_pipeline_seconds"]
    for r in efficiency
]

axes[0].bar(
    x, supervised,
    color="#3976A8",
    label="Supervised training and validation"
)

axes[0].bar(
    x, ssl_times,
    bottom=supervised,
    color="#D47B42",
    label="SSL pretraining pipeline"
)

axes[0].set_xticks(
    x, LABELS,
    rotation=25, ha="right"
)

axes[0].set_ylabel("Runtime (s)")
axes[0].legend(
    frameon=False, fontsize=8
)

for i, row in enumerate(efficiency):

    record = next(
        r for r in combined
        if r["model"] == row["method"]
    )

    axes[1].scatter(
        row["combined_pipeline_seconds"],
        float(record["reserved_dice_128"]),
        color=COLORS[i],
        s=75,
        label=LABELS[i]
    )

axes[1].set_xlabel("Combined pipeline runtime (s)")
axes[1].set_ylabel("Reserved-case Dice")
axes[1].set_ylim(0, 0.8)
axes[1].legend(
    frameon=False, fontsize=8
)

for ax, letter in zip(axes, "AB"):
    ax.text(
        -0.12, 1.05, letter,
        transform=ax.transAxes,
        fontweight="bold", fontsize=13
    )

save_figure(fig, "computational_efficiency")

# =========================================
# FIGURE 3: Burden and containment
# =========================================

fig, axes = plt.subplots(
    1, 2, figsize=(11, 4.5),
    constrained_layout=True
)

for ax, key, ylabel in zip(
    axes,
    [
        "outside_lung_percent_source_grid",
        "burden_error_pp_source_grid"
    ],
    [
        "Outside-lung predictions (%)",
        "Absolute burden error (percentage points)"
    ]
):

    values = [
        float(next(
            r[key] for r in combined
            if r["model"] == method
        ))
        for method in METHODS
    ]

    bars = ax.bar(
        x, values, color=COLORS
    )

    ax.bar_label(
        bars, fmt="%.2f",
        padding=3, fontsize=8
    )

    ax.set_xticks(
        x, LABELS,
        rotation=25, ha="right"
    )

    ax.set_ylabel(ylabel)
    ax.set_ylim(0, max(values)*1.2)

for ax, letter in zip(axes, "AB"):
    ax.text(
        -0.12, 1.05, letter,
        transform=ax.transAxes,
        fontweight="bold", fontsize=13
    )

save_figure(fig, "burden_and_containment")

# =========================================
# Final protocol
# =========================================

protocol = {
    "scope": "COVID supporting experiment",
    "cases": CASES,
    "models": METHODS,
    "physical_volume_formula":
        "Voxel count times absolute affine determinant divided by 1000",
    "volume_units": "mL, conditional on mask-header metadata",
    "ct_spatial_units": "unknown",
    "annotation_mask_spatial_units": "mm",
    "acquisition_level_verification": False,
    "volume_estimates_provisional": True,
    "surface_distances":
        "Original affine-derived header units retained",
    "runtime_comparison":
        "Observed pipeline wall-clock time; not isolated kernel timing",
    "ssl_pretraining_runtime_shared":
        "One pretrained encoder reused by SSL and proposed models",
    "training_performed": False,
    "threshold_changes": False,
    "limitations": [
        "Two reserved cases",
        "Single 3D model seed",
        "Supplied lung masks",
        "No trauma-specific diagnostic validation",
        "No independent acquisition metadata verification"
    ]
}

(OUT / "protocol.json").write_text(
    json.dumps(protocol, indent=2),
    encoding="utf-8"
)

print("\nPHYSICAL VOLUME RESULTS")

for row in volume_rows:
    print(json.dumps(row))

print("\nCOMPUTATIONAL EFFICIENCY")

for row in efficiency:
    print(json.dumps(row))

print("\nFINAL QUANTITATIVE ANALYSIS COMPLETE")
print("Volume evaluations:", len(volume_rows))
print("Master model records:", len(combined))
print("New quantitative figures: 3")
print("Saved:", OUT)

