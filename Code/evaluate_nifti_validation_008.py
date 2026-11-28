import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'Results/nifti_inference_20261122_133939_785454'
CASE = "coronacases_008"

report = json.loads((RUN / "report.json").read_text(encoding="utf-8"))
ct_path = Path(report["ct"])
lung_path = Path(report["lung"])

for path, key in (
    (ct_path, "ct_sha256"), (lung_path, "lung_sha256")
):
    if hashlib.sha256(path.read_bytes()).hexdigest() != report[key]:
        raise RuntimeError(f"Input changed since inference: {path}")

reference_path = ROOT / "archive/infection_mask" / f"{CASE}.nii"
prediction_path = RUN / "prediction_source_grid.nii.gz"

ct_image = nib.load(ct_path)
reference_image = nib.load(reference_path)
prediction_image = nib.load(prediction_path)
lung_image = nib.load(lung_path)

for image in (reference_image, prediction_image, lung_image):
    if image.shape != ct_image.shape or not np.allclose(
        image.affine, ct_image.affine, atol=1e-4, rtol=0
    ):
        raise RuntimeError("Source-grid alignment mismatch")

prediction_values = np.asarray(prediction_image.dataobj)
reference_values = np.asarray(reference_image.dataobj)
if (
    not np.isin(prediction_values, [0, 1]).all()
    or not np.isin(reference_values, [0, 1]).all()
):
    raise RuntimeError("Expected binary prediction and infection reference")

prediction = prediction_values > 0
reference = reference_values > 0
lung = np.asarray(lung_image.dataobj) > 0


def metrics(pred, target):
    tp = int(np.count_nonzero(pred & target))
    fp = int(np.count_nonzero(pred & ~target))
    fn = int(np.count_nonzero(~pred & target))
    return {
        "dice": 2 * tp / (2 * tp + fp + fn)
                if 2 * tp + fp + fn else 1.0,
        "iou": tp / (tp + fp + fn) if tp + fp + fn else 1.0,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
        "predicted_voxels": tp + fp,
        "reference_voxels": tp + fn,
        "tp": tp, "fp": fp, "fn": fn,
    }


source_metrics = metrics(prediction, reference)

with np.load(
    RUN / "prediction_model_grid.npz", allow_pickle=False
) as data:
    model_prediction = data["prediction"] > 0
with np.load(
    ROOT / "Processed_Data/CoronaCases128" / f"{CASE}.npz",
    allow_pickle=False
) as data:
    model_reference = data["target"] > 0

model_metrics = metrics(model_prediction, model_reference)

with (ROOT / "Results/three_seed_validation/per_case_metrics.csv").open(
    encoding="utf-8-sig", newline=""
) as f:
    expected = [
        row for row in csv.DictReader(f)
        if row["method"] == "lung_context"
        and int(row["seed"]) == 42 and row["case"] == CASE
    ]

if len(expected) != 1 or not np.isclose(
    model_metrics["dice"], float(expected[0]["dice"]),
    atol=1e-8, rtol=0
):
    raise RuntimeError("Model-grid Dice does not reproduce frozen result")

OUT = RUN / "source_grid_evaluation"
OUT.mkdir(exist_ok=True)

result = {
    "case": CASE,
    "method": report["method"],
    "seed": report["seed"],
    "checkpoint_sha256": report["checkpoint_sha256"],
    "reference_sha256": hashlib.sha256(
        reference_path.read_bytes()
    ).hexdigest(),
    "prediction_sha256": hashlib.sha256(
        prediction_path.read_bytes()
    ).hexdigest(),
    "model_grid_metric_reproduced": True,
    "model_grid": model_metrics,
    "source_grid": source_metrics,
    "source_prediction_outside_lung_voxels": int(
        np.count_nonzero(prediction & ~lung)
    ),
    "source_reference_outside_lung_voxels": int(
        np.count_nonzero(reference & ~lung)
    ),
    "limitations": [
        "One validation case and one fixed seed",
        "Source-grid and model-grid metrics use different reference sampling",
        "Upsampling does not recover discarded spatial detail",
        "No physical volume or surface distances in mm reported",
        "Supplied reference lung mask used",
        "COVID supporting experiment, not trauma validation",
    ],
}
(OUT / "metrics.json").write_text(
    json.dumps(result, indent=2), encoding="utf-8"
)

# Select slices by lung extent, independently of infection or performance.
lung_slices = np.flatnonzero(lung.any(axis=(0, 1)))
selected = [
    int(lung_slices[int(q * (len(lung_slices) - 1))])
    for q in (0.25, 0.5, 0.75)
]

fig, axes = plt.subplots(3, 3, figsize=(10, 10))
for row, z in enumerate(selected):
    ct_slice = np.asarray(ct_image.dataobj[:, :, z], dtype=np.float32).T
    pred = prediction[:, :, z].T
    target = reference[:, :, z].T

    axes[row, 0].imshow(ct_slice, cmap="gray", vmin=-1000, vmax=400)
    axes[row, 1].imshow(ct_slice, cmap="gray", vmin=-1000, vmax=400)
    axes[row, 1].imshow(
        np.ma.masked_where(~pred, pred),
        cmap="autumn", vmin=0, vmax=1, alpha=0.5
    )

    errors = np.zeros((*pred.shape, 3), dtype=np.float32)
    errors[pred & target] = [0, 0.8, 0]
    errors[pred & ~target] = [1, 0, 0]
    errors[~pred & target] = [0.2, 0.4, 1]
    axes[row, 2].imshow(errors)

    for axis, title in zip(
        axes[row],
        [f"CT | slice {z}", "Prediction overlay", "TP green / FP red / FN blue"]
    ):
        axis.set_title(title, fontsize=10)
        axis.axis("off")

fig.suptitle(
    f"{CASE} | original-grid evaluation | seed 42\n"
    f"Whole-case Dice={source_metrics['dice']:.4f} | "
    "COVID supporting experiment"
)
fig.text(
    0.5, 0.015,
    "Slices selected by lung extent. Array-plane display; "
    "not a standardized radiological orientation.",
    ha="center", fontsize=9
)
fig.tight_layout(rect=[0, 0.04, 1, 0.93])
figure_path = OUT / "source_grid_verification.png"
fig.savefig(figure_path, dpi=180)
fig.savefig(figure_path.with_suffix(".pdf"))
plt.close(fig)

print("Frozen model-grid Dice reproduced.")
print(json.dumps(result, indent=2))
print("Saved:", OUT)
