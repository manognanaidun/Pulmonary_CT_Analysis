import csv
import hashlib
import json
from datetime import datetime
from pathlib import Path

import nibabel as nib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "Results" / (
    "source_grid_burden_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f")
)


def verify_hash(path, expected):
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != expected:
        raise RuntimeError(f"File changed since evaluation: {path}")
    return actual


rows = []
provenance = []

for number in ("007", "008"):
    case = f"coronacases_{number}"
    expected_ct = (
        ROOT / "archive/ct_scans" / f"coronacases_org_{number}.nii"
    ).resolve()

    candidates = []
    for folder in (ROOT / "Results").glob("nifti_inference_*"):
        report_path = folder / "report.json"
        metrics_path = folder / "source_grid_evaluation/metrics.json"
        if not report_path.is_file() or not metrics_path.is_file():
            continue
        report = json.loads(report_path.read_text(encoding="utf-8"))
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        if (
            Path(report["ct"]).resolve() == expected_ct
            and report.get("seed") == 42
            and metrics.get("case") == case
            and metrics.get("model_grid_metric_reproduced") is True
            and report.get("export_geometry_and_data_verified") is True
        ):
            candidates.append((folder, report, metrics))

    if not candidates:
        raise RuntimeError(f"No evaluated prediction found for {case}")

    folder, report, metrics = sorted(
        candidates, key=lambda item: item[0].name
    )[-1]

    lung_path = Path(report["lung"])
    prediction_path = folder / "prediction_source_grid.nii.gz"
    reference_path = ROOT / "archive/infection_mask" / f"{case}.nii"

    hashes = {
        "lung": verify_hash(lung_path, report["lung_sha256"]),
        "prediction": verify_hash(
            prediction_path, metrics["prediction_sha256"]
        ),
        "reference": verify_hash(
            reference_path, metrics["reference_sha256"]
        ),
    }

    images = [
        nib.load(lung_path),
        nib.load(prediction_path),
        nib.load(reference_path),
    ]
    for image in images[1:]:
        if image.shape != images[0].shape or not np.allclose(
            image.affine, images[0].affine, atol=1e-4, rtol=0
        ):
            raise RuntimeError(f"Grid mismatch: {case}")

    values = [np.asarray(image.dataobj) for image in images]
    if not np.isin(values[0], [0, 1, 2]).all():
        raise RuntimeError("Unexpected lung-mask labels")
    if any(not np.isin(v, [0, 1]).all() for v in values[1:]):
        raise RuntimeError("Expected binary infection masks")

    lung, prediction, reference = [v > 0 for v in values]
    lung_count = int(lung.sum())
    if lung_count == 0:
        raise RuntimeError("Empty lung mask")

    pred_inside = int(np.count_nonzero(prediction & lung))
    ref_inside = int(np.count_nonzero(reference & lung))
    pred_percent = 100 * pred_inside / lung_count
    ref_percent = 100 * ref_inside / lung_count

    row = {
        "case": case,
        "method": report["method"],
        "seed": 42,
        "lung_voxels": lung_count,
        "predicted_infection_voxels_inside_lung": pred_inside,
        "reference_infection_voxels_inside_lung": ref_inside,
        "predicted_infection_percent_of_lung": pred_percent,
        "reference_infection_percent_of_lung": ref_percent,
        "signed_error_percentage_points": pred_percent - ref_percent,
        "absolute_error_percentage_points": abs(pred_percent - ref_percent),
        "predicted_voxels_outside_lung": int(
            np.count_nonzero(prediction & ~lung)
        ),
        "reference_voxels_outside_lung": int(
            np.count_nonzero(reference & ~lung)
        ),
    }
    rows.append(row)
    provenance.append({
        "case": case,
        "inference_folder": str(folder),
        "checkpoint_sha256": report["checkpoint_sha256"],
        "file_hashes": hashes,
    })

    print(
        f"{case} | predicted={pred_percent:.3f}% | "
        f"reference={ref_percent:.3f}% | "
        f"error={pred_percent-ref_percent:+.3f} percentage points",
        flush=True,
    )

OUT.mkdir(parents=True, exist_ok=False)
with (OUT / "infection_burden.csv").open(
    "w", newline="", encoding="utf-8"
) as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)

summary = {
    "cases": len(rows),
    "seed": 42,
    "mean_absolute_error_percentage_points": float(np.mean([
        r["absolute_error_percentage_points"] for r in rows
    ])),
    "mean_signed_error_percentage_points": float(np.mean([
        r["signed_error_percentage_points"] for r in rows
    ])),
    "definition": (
        "100 * infection foreground voxels inside supplied lung "
        "/ supplied lung foreground voxels, on original grid"
    ),
    "physical_volume_ml": None,
    "limitations": [
        "Two validation cases, one fixed seed; exploratory evaluation",
        "Supplied lung segmentation required",
        "Predictions are intersected with lung only for burden calculation",
        "Saved predictions and previously reported Dice remain unchanged",
        "Percentage measures spatial extent, not clinical severity",
        "No mL estimate because spatial units are unverified",
        "COVID infection quantification, not hemorrhage quantification",
    ],
}
(OUT / "summary.json").write_text(
    json.dumps(summary, indent=2), encoding="utf-8"
)
(OUT / "provenance.json").write_text(
    json.dumps(provenance, indent=2), encoding="utf-8"
)

print("\nSUMMARY")
print(json.dumps(summary, indent=2))
print("Saved:", OUT)
