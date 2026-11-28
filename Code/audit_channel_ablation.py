import csv
import hashlib
import json
from datetime import datetime
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from scipy.ndimage import (
    binary_erosion, binary_dilation,
    distance_transform_edt, generate_binary_structure,
)
from torch.nn.functional import interpolate

from compact_unet_leaky import CompactUNet

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "Processed_Data/CoronaCases128"
CASES = ("coronacases_007", "coronacases_008")
METHODS = {
    "baseline": ["ct"],
    "lung_context": ["ct", "lung"],
    "lung_distance": ["ct", "lung", "distance"],
}
CONDITIONS = (
    "reference",
    "lung_only_eroded",
    "lung_only_dilated",
    "distance_only_eroded",
    "distance_only_dilated",
)
STRUCTURE = generate_binary_structure(3, 1)  # Six-connected footprint.
torch.set_num_threads(4)


def resize(volume, nearest=False):
    tensor = torch.from_numpy(
        np.ascontiguousarray(volume.transpose(2, 1, 0), dtype=np.float32)
    )[:, None]
    options = {} if nearest else {"align_corners": False}
    return interpolate(
        tensor, size=(128, 128),
        mode="nearest" if nearest else "bilinear", **options
    )[:, 0].numpy()


def distance_input(mask, spacing):
    # Same padded, spacing-aware 3D calculation as preprocessing.
    padded = np.pad(mask, 1, constant_values=False)
    raw = distance_transform_edt(padded, sampling=spacing)
    distance = raw[1:-1, 1:-1, 1:-1].astype(np.float32)
    del raw, padded
    maximum = float(distance.max())
    if maximum <= 0:
        raise RuntimeError("Empty/invalid distance map")
    distance /= maximum
    return resize(distance)


def score(prediction, reference):
    tp = int(np.count_nonzero(prediction & reference))
    fp = int(np.count_nonzero(prediction & ~reference))
    fn = int(np.count_nonzero(~prediction & reference))
    denominator = 2 * tp + fp + fn
    return {
        "dice": 2 * tp / denominator if denominator else 1.0,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
    }


# Validate all nine checkpoints before computation.
with (ROOT / "checkpoint_manifest.csv").open(
    encoding="utf-8-sig", newline=""
) as f:
    manifest = list(csv.DictReader(f))

jobs = []
for method, keys in METHODS.items():
    for seed in (42, 43, 44):
        matches = [
            r for r in manifest
            if r["method"] == method and int(r["seed"]) == seed
            and r["relative_path"].replace("\\", "/").endswith(
                "/best_model.pt"
            )
        ]
        if len(matches) != 1:
            raise RuntimeError(f"Missing/ambiguous checkpoint: {method}/{seed}")
        path = ROOT / matches[0]["relative_path"].replace("\\", "/")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest.lower() != matches[0]["sha256"].lower():
            raise RuntimeError(f"Checkpoint hash mismatch: {path}")
        state = torch.load(path, map_location="cpu", weights_only=True)
        if (
            state["seed"] != seed
            or state["in_channels"] != len(keys)
            or state["split"]["validation"] != list(CASES)
        ):
            raise RuntimeError("Unexpected checkpoint metadata")
        jobs.append((method, keys, seed, state, digest))

OUT = ROOT / "Results" / (
    "validation_channel_ablation_" +
    datetime.now().strftime("%Y%m%d_%H%M%S_%f")
)
OUT.mkdir(parents=True, exist_ok=False)
rows = []
input_checks = []

for case in CASES:
    print(f"\nPREPARING {case}", flush=True)
    with np.load(DATA / f"{case}.npz", allow_pickle=False) as data:
        ct = data["ct"].astype(np.float32)
        reference = data["target"] > 0
        saved_lung = data["lung"] > 0
        saved_distance = data["distance"].astype(np.float32)
        original_shape = tuple(data["original_shape"].tolist())
        original_affine = data["original_affine"].copy()

    lung_path = ROOT / "archive" / "lung_mask" / f"{case}.nii"
    if not lung_path.is_file():
        raise FileNotFoundError(f"Original lung mask missing: {lung_path}")

    image = nib.load(lung_path)
    if image.shape != original_shape or not np.allclose(
        image.affine, original_affine, atol=1e-4, rtol=0
    ):
        raise RuntimeError("Original lung grid differs from processed metadata")

    matrix = image.affine[:3, :3]
    spacing = np.linalg.norm(matrix, axis=0)
    if np.any(spacing <= 0) or not np.allclose(
        (matrix / spacing).T @ (matrix / spacing),
        np.eye(3), atol=1e-4
    ):
        raise RuntimeError("Invalid/sheared source grid")

    original = np.asarray(image.dataobj) > 0
    original_count = int(original.sum())

    for condition in CONDITIONS:
        if condition == "reference":
            changed = original
        elif condition.endswith("_eroded"):
            changed = binary_erosion(
                original, structure=STRUCTURE, iterations=1, border_value=0
            )
        else:
            changed = binary_dilation(
                original, structure=STRUCTURE, iterations=1, border_value=0
            )

        perturbed_lung = resize(changed, nearest=True) > 0.5
        perturbed_distance = distance_input(changed, spacing)

        # Deliberately isolate the input channels.
        if condition.startswith("lung_only_"):
            lung = perturbed_lung
            distance = saved_distance
        elif condition.startswith("distance_only_"):
            lung = saved_lung
            distance = perturbed_distance
        else:
            lung = perturbed_lung
            distance = perturbed_distance

        if condition == "reference":
            if not np.array_equal(lung, saved_lung):
                raise RuntimeError("Unchanged lung does not reproduce saved input")
            error = float(np.max(np.abs(distance - saved_distance)))
            if not np.allclose(
                distance, saved_distance, atol=1e-6, rtol=1e-5
            ):
                raise RuntimeError(
                    f"Unchanged distance does not reproduce saved input: {error}"
                )
            print(
                f"Reference inputs reproduced; max distance difference={error:.3g}",
                flush=True,
            )

        input_checks.append({
            "case": case,
            "condition": condition,
            "lung_channel_changed": condition.startswith("lung_only_"),
            "distance_channel_changed": condition.startswith("distance_only_"),
            "source_lung_voxels": int(changed.sum()),
            "source_lung_change_percent": (
                100 * (int(changed.sum()) - original_count) / original_count
            ),
            "mask_sha256": hashlib.sha256(
                np.ascontiguousarray(changed).tobytes()
            ).hexdigest(),
            "source_mask_sha256": hashlib.sha256(
                lung_path.read_bytes()
            ).hexdigest(),
        })

        arrays = {
            "ct": ct, "lung": lung.astype(np.float32),
            "distance": distance,
        }

        for method, keys, seed, state, digest in jobs:
            # CT-only input is unchanged: reuse its reference prediction.
            if method == "baseline" and condition != "reference":
                continue

            model = CompactUNet(
                in_channels=len(keys), base=state["base"]
            )
            model.load_state_dict(state["model_state_dict"], strict=True)
            model.eval()

            prediction = np.empty(reference.shape, dtype=bool)
            with torch.inference_mode():
                for start in range(0, len(ct), 8):
                    batch = np.stack(
                        [arrays[k][start:start+8] for k in keys], axis=1
                    )
                    probability = torch.sigmoid(model(torch.from_numpy(
                        np.ascontiguousarray(batch, dtype=np.float32)
                    )))[:, 0].numpy()
                    if not np.isfinite(probability).all():
                        raise RuntimeError("Nonfinite prediction")
                    prediction[start:start+len(probability)] = probability >= 0.5

            metrics = score(prediction, reference)
            outside = int(np.count_nonzero(prediction & ~saved_lung))
            count = int(prediction.sum())
            rows.append({
                "case": case, "condition": condition,
                "method": method, "seed": seed,
                "checkpoint_sha256": digest,
                **metrics,
                "predicted_voxels": count,
                "outside_reference_lung_voxels": outside,
                "outside_reference_lung_percent": (
                    100 * outside / count if count else None
                ),
            })
            print(
                f"{condition} | {method} | seed {seed} | "
                f"Dice={metrics['dice']:.4f}",
                flush=True,
            )

    # Copy the invariant CT-only results for paired comparisons.
    baseline_rows = [
        r for r in rows
        if r["case"] == case and r["method"] == "baseline"
        and r["condition"] == "reference"
    ]
    for condition in CONDITIONS[1:]:
        for row in baseline_rows:
            rows.append({**row, "condition": condition})

# Paired change relative to each model's own unchanged-mask score.
for row in rows:
    clean = next(
        r for r in rows
        if r["case"] == row["case"]
        and r["method"] == row["method"]
        and r["seed"] == row["seed"]
        and r["condition"] == "reference"
    )
    row["dice_change_from_reference"] = row["dice"] - clean["dice"]

with (OUT / "per_case_metrics.csv").open(
    "w", newline="", encoding="utf-8"
) as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)

summary = []
print("\nSUMMARY: case means within each seed; then mean across seeds")
for method in METHODS:
    for condition in CONDITIONS:
        seed_dice, seed_change = [], []
        for seed in (42, 43, 44):
            selected = [
                r for r in rows if r["method"] == method
                and r["condition"] == condition and r["seed"] == seed
            ]
            if len(selected) != 2:
                raise RuntimeError("Incomplete result group")
            seed_dice.append(np.mean([r["dice"] for r in selected]))
            seed_change.append(np.mean([
                r["dice_change_from_reference"] for r in selected
            ]))
        entry = {
            "method": method, "condition": condition,
            "mean_dice": float(np.mean(seed_dice)),
            "dice_seed_sd": float(np.std(seed_dice, ddof=1)),
            "mean_paired_dice_change": float(np.mean(seed_change)),
            "paired_change_seed_sd": float(np.std(seed_change, ddof=1)),
        }
        summary.append(entry)
        print(json.dumps(entry), flush=True)

(OUT / "summary.json").write_text(
    json.dumps(summary, indent=2), encoding="utf-8"
)
(OUT / "input_checks.json").write_text(
    json.dumps(input_checks, indent=2), encoding="utf-8"
)
(OUT / "protocol.json").write_text(json.dumps({
    "scope": "Exploratory validation-only channel ablation",
    "cases": list(CASES),
    "conditions": list(CONDITIONS),
    "perturbation": "One iteration, six-connected 3D voxel footprint",
    "physical_perturbation_size": (
        "Not fixed in mm; depends on native voxel sampling"
    ),
    "distance": (
        "Recomputed on perturbed native 3D mask using original spacing, "
        "zero padding and per-volume maximum normalization, then resized"
    ),
    "ct_and_infection_reference": "Unchanged",
    "channel_intervention": (
        "lung_only: change binary lung, retain saved distance; "
        "distance_only: retain saved lung, change distance"
    ),
    "threshold": 0.5,
    "postprocessing": "None",
    "outside_lung_evaluation": "Always against unchanged supplied lung mask",
    "baseline": "Inferred once per case/seed; reused across conditions",
    "retraining": False,
    "heldout_cases_accessed": False,
    "limitations": [
        "Controlled morphology is not a model of clinical segmentation errors",
        "Two validation cases only",
        "Seed SD is not patient-level uncertainty",
        "Lung and distance inputs are intentionally inconsistent in ablations",
        "These are diagnostic interventions, not realistic deployment inputs",
        "Source-mask changes in input_checks describe the perturbation used "
        "to construct the changed channel",
        "COVID supporting experiment, not trauma validation"
    ],
}, indent=2), encoding="utf-8")

print("\nFINISHED. Saved:", OUT)
