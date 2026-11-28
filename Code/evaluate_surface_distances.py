from pathlib import Path
from datetime import datetime
import json
import csv
import gc
import time

import numpy as np
import nibabel as nib
from scipy import ndimage

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]

RUN = ROOT / "Results" / (
    "final_anatomical_quantification_20261126_221215_030207"
)

OUT = ROOT / "Results" / (
    "surface_distance_evaluation_" +
    datetime.now().strftime("%Y%m%d_%H%M%S_%f")
)

OUT.mkdir(parents=True, exist_ok=False)

METHODS = [
    "unet", "supervised", "ssl",
    "anatomy", "proposed"
]

LABELS = [
    "3D U-Net", "Swin", "SSL Swin",
    "Anatomical Swin", "Proposed"
]

CASES = [9, 10]

TOLERANCES = [1.0, 2.0, 3.0]

STRUCTURE = ndimage.generate_binary_structure(
    3, 1
)

rows = []


def save_csv(path, records):

    with path.open(
        "w", newline="", encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f, fieldnames=list(records[0])
        )

        writer.writeheader()
        writer.writerows(records)


def surface(mask):

    eroded = ndimage.binary_erosion(
        mask,
        structure=STRUCTURE,
        border_value=0
    )

    return mask & ~eroded


def crop_union(pred, target):

    union = pred | target

    if not union.any():
        return pred, target

    bounds = []

    for axis in range(3):

        other = tuple(
            a for a in range(3)
            if a != axis
        )

        occupied = np.flatnonzero(
            union.any(axis=other)
        )

        start = max(
            int(occupied[0])-1, 0
        )

        end = min(
            int(occupied[-1])+2,
            union.shape[axis]
        )

        bounds.append(slice(start, end))

    region = tuple(bounds)

    return (
        pred[region].copy(),
        target[region].copy()
    )


def calculate_surface_metrics(
    pred, target, spacing
):

    result = {
        "hd95": None,
        "hd100": None,
        "assd": None,
        "predicted_surface_voxels": 0,
        "reference_surface_voxels": 0,
        "surface_dice_1": None,
        "surface_dice_2": None,
        "surface_dice_3": None,
        "status": "undefined"
    }

    if not pred.any() or not target.any():

        result["status"] = (
            "empty_prediction_or_reference"
        )

        return result

    pred, target = crop_union(
        pred, target
    )

    ps = surface(pred)
    ts = surface(target)

    # Predicted surface -> reference surface.
    distance = ndimage.distance_transform_edt(
        ~ts, sampling=spacing
    )

    p_to_t = distance[ps].copy()

    del distance
    gc.collect()

    # Reference surface -> predicted surface.
    distance = ndimage.distance_transform_edt(
        ~ps, sampling=spacing
    )

    t_to_p = distance[ts].copy()

    del distance
    gc.collect()

    assert p_to_t.size > 0
    assert t_to_p.size > 0

    result["hd95"] = float(max(
        np.percentile(p_to_t, 95),
        np.percentile(t_to_p, 95)
    ))

    result["hd100"] = float(max(
        p_to_t.max(),
        t_to_p.max()
    ))

    result["assd"] = float(
        (p_to_t.sum() + t_to_p.sum())
        / (p_to_t.size + t_to_p.size)
    )

    result["predicted_surface_voxels"] = (
        int(p_to_t.size)
    )

    result["reference_surface_voxels"] = (
        int(t_to_p.size)
    )

    for tolerance in TOLERANCES:

        matched = (
            np.count_nonzero(
                p_to_t <= tolerance
            )
            + np.count_nonzero(
                t_to_p <= tolerance
            )
        )

        result[
            f"surface_dice_{int(tolerance)}"
        ] = float(
            matched /
            (p_to_t.size + t_to_p.size)
        )

    result["status"] = "complete"

    return result


# ==========================================
# Synthetic verification before patient data
# ==========================================

test = np.zeros(
    (16, 16, 16), dtype=bool
)

test[4:10, 4:10, 4:10] = True

identical = calculate_surface_metrics(
    test, test, (1,1,1)
)

assert identical["hd95"] == 0
assert identical["hd100"] == 0
assert identical["assd"] == 0
assert identical["surface_dice_1"] == 1

a = np.zeros_like(test)
b = np.zeros_like(test)

a[5,5,5] = True
b[7,5,5] = True

shifted = calculate_surface_metrics(
    a, b, (2,1,1)
)

assert shifted["hd95"] == 4
assert shifted["hd100"] == 4
assert shifted["assd"] == 4
assert shifted["surface_dice_3"] == 0

print("Identical-mask verification: PASS")
print("Known anisotropic distance test: PASS")

start_all = time.perf_counter()

# ==========================================
# Original-grid surface evaluation
# ==========================================

for number in CASES:

    case = f"coronacases_{number:03d}"

    target_img = nib.load(
        ROOT / "archive/infection_mask" /
        f"{case}.nii"
    )

    target = (
        np.asarray(target_img.dataobj) > 0
    )

    matrix = target_img.affine[:3,:3]

    spacing = np.linalg.norm(
        matrix, axis=0
    )

    assert np.all(spacing > 0)

    directions = matrix / spacing

    assert np.allclose(
        directions.T @ directions,
        np.eye(3), atol=1e-4
    )

    spatial_unit = (
        target_img.header.get_xyzt_units()[0]
    )

    for method in METHODS:

        print(
            f"\nEvaluating {case} | {method}",
            flush=True
        )

        pred_img = nib.load(
            RUN / "NIfTI" /
            f"{case}_{method}_segmentation.nii.gz"
        )

        assert pred_img.shape == target_img.shape

        assert np.allclose(
            pred_img.affine,
            target_img.affine,
            atol=1e-4, rtol=0
        )

        pred = (
            np.asarray(pred_img.dataobj) > 0
        )

        result = calculate_surface_metrics(
            pred, target, spacing
        )

        row = {
            "case": case,
            "method": method,
            "spatial_unit": spatial_unit,
            "distance_unit": "affine_header_units",
            **result
        }

        rows.append(row)

        print(json.dumps(row), flush=True)

        save_csv(
            OUT / "per_case_surface_metrics.csv",
            rows
        )

        del pred, pred_img
        gc.collect()

    del target, target_img
    gc.collect()

assert len(rows) == 10

# ==========================================
# Aggregate metrics
# ==========================================

aggregate = []

for method in METHODS:

    selected = [
        r for r in rows
        if r["method"] == method
    ]

    record = {"method": method}

    for key in (
        "hd95", "hd100", "assd",
        "surface_dice_1",
        "surface_dice_2",
        "surface_dice_3"
    ):

        values = [
            r[key] for r in selected
            if r[key] is not None
        ]

        record["mean_" + key] = (
            float(np.mean(values))
            if values else None
        )

        record["defined_cases_" + key] = (
            len(values)
        )

    aggregate.append(record)

save_csv(
    OUT / "aggregate_surface_metrics.csv",
    aggregate
)

# ==========================================
# Publication figure
# ==========================================

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42
})

fig, axes = plt.subplots(
    2, 2, figsize=(11, 7),
    constrained_layout=True
)

x = np.arange(len(METHODS))
width = 0.35

for ax, key, title, ylabel in zip(
    axes.flat,
    [
        "hd95",
        "assd",
        "hd100",
        "surface_dice_2"
    ],
    [
        "95th-percentile Hausdorff distance",
        "Average symmetric surface distance",
        "Maximum Hausdorff distance",
        "Surface Dice at tolerance 2"
    ],
    [
        "HD95 (header units)",
        "ASSD (header units)",
        "HD100 (header units)",
        "Surface Dice"
    ]
):

    for i, number in enumerate(CASES):

        case = f"coronacases_{number:03d}"

        values = []

        for method in METHODS:

            record = next(
                r for r in rows
                if r["method"] == method
                and r["case"] == case
            )

            value = record[key]

            values.append(
                value if value is not None
                else np.nan
            )

        ax.bar(
            x + (i-0.5)*width,
            values,
            width,
            color=["#3976A8", "#299D8F"][i],
            label=f"Case {number:03d}"
        )

    ax.set_xticks(
        x, LABELS,
        rotation=20, ha="right"
    )

    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=0.15)

    if key == "surface_dice_2":
        ax.set_ylim(0, 1.05)

for ax, letter in zip(
    axes.flat, "ABCD"
):

    ax.text(
        -0.10, 1.06, letter,
        transform=ax.transAxes,
        fontsize=12,
        fontweight="bold"
    )

axes[0,0].legend(
    frameon=False
)

for ext in ("png", "pdf"):

    fig.savefig(
        OUT / f"surface_distance_comparison.{ext}",
        dpi=600, bbox_inches="tight"
    )

plt.close(fig)

protocol = {
    "source": RUN.relative_to(ROOT).as_posix(),
    "evaluation_grid": "Original NIfTI grid",
    "cases": CASES,
    "models": METHODS,
    "surface_definition":
        "Binary mask minus 6-connected erosion",
    "hd95_definition":
        "Maximum of the two directed 95th percentiles",
    "hd100_definition":
        "Maximum of both directed surface distances",
    "assd_definition":
        "Mean of pooled bidirectional surface distances",
    "surface_dice_definition":
        "Fraction of surface voxel centers within tolerance",
    "surface_dice_area_weighted": False,
    "distance_sampling":
        "Source affine axis norms",
    "distance_units":
        "Unverified affine header units, not mm",
    "surface_dice_tolerances": TOLERANCES,
    "empty_mask_policy":
        "Undefined metrics recorded as null",
    "synthetic_tests": "PASS",
    "training_performed": False,
    "threshold_changes": False,
    "runtime_seconds":
        time.perf_counter()-start_all,
    "scope": "COVID supporting experiment"
}

(OUT / "protocol.json").write_text(
    json.dumps(protocol, indent=2),
    encoding="utf-8"
)

print("\nAGGREGATE SURFACE METRICS")

for record in aggregate:
    print(json.dumps(record))

print("\nSURFACE DISTANCE EVALUATION COMPLETE")
print("Evaluations:", len(rows))
print("Synthetic verification: PASS")
print("Physical units: NOT VERIFIED")
print("Saved:", OUT)

