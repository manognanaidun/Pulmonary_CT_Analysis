from pathlib import Path
from datetime import datetime
import json
import csv
import hashlib
import time

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from compact_unet3d import CompactUNet3D
from compact_swin3d import CompactSwin3D

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "Processed_Data/CoronaCases128"

MANIFEST = ROOT / (
    "Final_Deliverables/Protocols/"
    "frozen_3d_evaluation_manifest.json"
)

manifest = json.loads(
    MANIFEST.read_text(encoding="utf-8-sig")
)

assert len(manifest["models"]) == 17

CASES = manifest["reserved_cases"]
PATCH = tuple(manifest["patch_size"])
STRIDE = tuple(manifest["stride"])

assert set(CASES) == {
    "coronacases_009",
    "coronacases_010"
}

torch.set_num_threads(4)

OUT = ROOT / "Results" / (
    "final_3d_reserved_evaluation_" +
    datetime.now().strftime("%Y%m%d_%H%M%S_%f")
)

OUT.mkdir(parents=True, exist_ok=False)
(OUT / "Predictions").mkdir()

def sha256(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()

# Verify every checkpoint before accessing cases.
for spec in manifest["models"]:

    checkpoint = ROOT / spec["checkpoint"]

    assert sha256(checkpoint) == \
        spec["checkpoint_sha256"]

    assert set(
        spec["training_cases"]
    ).isdisjoint(CASES)

print("All 17 checkpoint hashes verified.")
print("Frozen training-case separation verified.")

(OUT / "evaluation_protocol.json").write_text(
    json.dumps({
        "manifest": manifest,
        "manifest_sha256": sha256(MANIFEST),
        "threshold_tuning": False,
        "model_training": False,
        "evaluation_grid": "128x128, all slices",
        "scope": "COVID supporting experiment"
    }, indent=2),
    encoding="utf-8"
)

def starts(length, size, stride):

    assert length >= size

    positions = list(
        range(0, length-size+1, stride)
    )

    if positions[-1] != length-size:
        positions.append(length-size)

    return positions


coordinates = np.meshgrid(
    *[
        np.linspace(-1, 1, p)
        for p in PATCH
    ],
    indexing="ij"
)

radius = sum(c*c for c in coordinates)

weights = np.exp(
    -radius / (
        2*manifest["gaussian_sigma_normalized"]**2
    )
)

weights /= weights.max()

weights = np.maximum(
    weights,
    manifest["minimum_gaussian_weight"]
).astype(np.float32)


def load_model(spec):

    if spec["architecture"] == "CompactUNet3D":

        model = CompactUNet3D(
            in_channels=spec["input_channels"],
            base=spec["base_channels"]
        )

    elif spec["architecture"] == "CompactSwin3D":

        model = CompactSwin3D(
            in_channels=spec["input_channels"],
            dim=spec["embedding_dimension"]
        )

    else:
        raise RuntimeError("Unknown architecture")

    checkpoint = torch.load(
        ROOT / spec["checkpoint"],
        map_location="cpu",
        weights_only=True
    )

    assert checkpoint["epoch"] == \
        spec["checkpoint_epoch"]

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True
    )

    return model.eval()


@torch.inference_mode()
def predict(model, inputs):

    shape = inputs.shape[1:]

    total = np.zeros(
        shape, dtype=np.float32
    )

    denominator = np.zeros_like(total)

    positions = [
        starts(s, p, st)
        for s, p, st in zip(
            shape, PATCH, STRIDE
        )
    ]

    for z in positions[0]:
        for y in positions[1]:
            for x in positions[2]:

                region = (
                    slice(z, z+PATCH[0]),
                    slice(y, y+PATCH[1]),
                    slice(x, x+PATCH[2])
                )

                tensor = torch.from_numpy(
                    inputs[
                        (slice(None),) + region
                    ].copy()
                )[None]

                probability = torch.sigmoid(
                    model(tensor)
                )[0,0].numpy()

                total[region] += \
                    probability * weights

                denominator[region] += weights

    assert np.all(denominator > 0)

    result = total / denominator

    assert np.isfinite(result).all()

    return result


def metrics(pred, target, lung):

    tp = int(np.count_nonzero(pred & target))
    fp = int(np.count_nonzero(pred & ~target))
    fn = int(np.count_nonzero(~pred & target))
    tn = int(np.count_nonzero(~pred & ~target))

    predicted = int(pred.sum())
    reference = int(target.sum())
    lung_count = int(lung.sum())

    def ratio(a, b):
        return float(a/b) if b else None

    predicted_burden = 100 * ratio(
        np.count_nonzero(pred & lung),
        lung_count
    )

    reference_burden = 100 * ratio(
        np.count_nonzero(target & lung),
        lung_count
    )

    return {
        "dice": ratio(2*tp, 2*tp+fp+fn),
        "iou": ratio(tp, tp+fp+fn),
        "precision": ratio(tp, tp+fp),
        "recall": ratio(tp, tp+fn),
        "specificity": ratio(tn, tn+fp),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "predicted_voxels": predicted,
        "reference_voxels": reference,
        "outside_lung_percent": (
            100*ratio(
                np.count_nonzero(pred & ~lung),
                predicted
            ) if predicted else None
        ),
        "predicted_intralung_burden_percent":
            predicted_burden,
        "reference_intralung_burden_percent":
            reference_burden,
        "absolute_burden_error_pp":
            abs(predicted_burden-reference_burden)
    }


def save_csv(path, rows):

    with path.open(
        "w", newline="", encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f, fieldnames=list(rows[0])
        )

        writer.writeheader()
        writer.writerows(rows)


rows = []
start_all = time.perf_counter()

for index, spec in enumerate(
    manifest["models"], 1
):

    method = spec["method"]
    n = spec["labeled_cases"]

    name = f"{method}_{n}cases"

    print(
        f"\n===== MODEL {index}/17 | {name} =====",
        flush=True
    )

    model = load_model(spec)

    for case in CASES:

        start = time.perf_counter()

        with np.load(DATA / f"{case}.npz") as f:

            ct = f["ct"].astype(np.float32)
            lung = f["lung"] > 0
            distance = f["distance"].astype(np.float32)

        assert ct.shape == lung.shape == distance.shape
        assert np.isfinite(ct).all()
        assert np.isfinite(distance).all()
        assert lung.any()

        if spec["input_channels"] == 3:

            inputs = np.stack([
                ct,
                lung.astype(np.float32),
                distance
            ])

        else:
            inputs = ct[None]

        probability = predict(model, inputs)

        prediction = probability >= spec["threshold"]

        inference_seconds = (
            time.perf_counter()-start
        )

        # Infection labels are loaded only after inference.
        with np.load(DATA / f"{case}.npz") as f:
            target = f["target"] > 0

        assert prediction.shape == target.shape

        result = metrics(
            prediction, target, lung
        )

        row = {
            "method": method,
            "labeled_cases": n,
            "label_percent": 100*n/6,
            "case": case,
            "threshold": spec["threshold"],
            "validation_dice": spec["validation_dice"],
            "inference_seconds": inference_seconds,
            **result
        }

        rows.append(row)

        np.savez_compressed(
            OUT / "Predictions" /
            f"{name}_{case}.npz",
            prediction=prediction.astype(np.uint8),
            probability=probability.astype(np.float32)
        )

        save_csv(
            OUT / "per_case_metrics.csv", rows
        )

        print(
            f"{case} | "
            f"Dice={result['dice']:.4f} | "
            f"Time={inference_seconds:.2f}s",
            flush=True
        )

    del model

assert len(rows) == 34

aggregate = []

for spec in manifest["models"]:

    method = spec["method"]
    n = spec["labeled_cases"]

    selected = [
        r for r in rows
        if r["method"] == method
        and r["labeled_cases"] == n
    ]

    assert len(selected) == 2

    record = {
        "method": method,
        "labeled_cases": n,
        "label_percent": 100*n/6,
        "validation_dice": spec["validation_dice"],
        "threshold": spec["threshold"]
    }

    for key in (
        "dice", "iou", "precision",
        "recall", "specificity",
        "outside_lung_percent",
        "absolute_burden_error_pp",
        "inference_seconds"
    ):

        values = [
            r[key] for r in selected
            if r[key] is not None
        ]

        record["mean_"+key] = (
            float(np.mean(values))
            if values else None
        )

        record["defined_cases_"+key] = len(values)

    aggregate.append(record)

save_csv(
    OUT / "aggregate_metrics.csv",
    aggregate
)

# =====================================
# FIGURE 1: Full-budget comparison
# =====================================

order = [
    "unet", "supervised", "ssl",
    "anatomy", "proposed"
]

labels = [
    "3D U-Net", "Swin", "SSL Swin",
    "Anatomical Swin", "Proposed"
]

full = [
    next(
        r for r in aggregate
        if r["method"] == method
        and r["labeled_cases"] == 6
    )
    for method in order
]

plt.rcParams.update({
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42
})

fig, ax = plt.subplots(
    figsize=(9,4.5),
    constrained_layout=True
)

x = np.arange(len(full))
w = 0.34

b1 = ax.bar(
    x-w/2,
    [r["validation_dice"] for r in full],
    w, color="#3976A8",
    label="Validation"
)

b2 = ax.bar(
    x+w/2,
    [r["mean_dice"] for r in full],
    w, color="#299D8F",
    label="Reserved cases"
)

ax.bar_label(b1, fmt="%.3f", padding=3, fontsize=8)
ax.bar_label(b2, fmt="%.3f", padding=3, fontsize=8)

ax.set_xticks(x, labels)
ax.set_ylabel("Mean Dice")
ax.set_ylim(0,1.08)
ax.legend(frameon=False)

fig.savefig(
    OUT / "full_budget_comparison.png",
    dpi=600, bbox_inches="tight"
)

fig.savefig(
    OUT / "full_budget_comparison.pdf",
    bbox_inches="tight"
)

plt.close(fig)

# =====================================
# FIGURE 2: Reserved label efficiency
# =====================================

fig, ax = plt.subplots(
    figsize=(7,4.5),
    constrained_layout=True
)

styles = {
    "supervised": ("Supervised Swin", "#3976A8"),
    "ssl": ("SSL Swin", "#D47B42"),
    "anatomy": ("Anatomical Swin", "#777777"),
    "proposed": ("Proposed framework", "#299D8F")
}

for method, (label, color) in styles.items():

    selected = sorted(
        [r for r in aggregate if r["method"] == method],
        key=lambda r: r["labeled_cases"]
    )

    ax.plot(
        [r["label_percent"] for r in selected],
        [r["mean_dice"] for r in selected],
        marker="o", linewidth=1.8,
        color=color, label=label
    )

ax.set_xlabel("Infection-labeled training volumes (%)")
ax.set_ylabel("Reserved-case Dice")
ax.set_xticks(
    [100/6, 200/6, 50, 100],
    ["16.7", "33.3", "50", "100"]
)
ax.set_ylim(0,1)
ax.legend(frameon=False)
ax.grid(alpha=0.15)

fig.savefig(
    OUT / "reserved_label_efficiency.png",
    dpi=600, bbox_inches="tight"
)

fig.savefig(
    OUT / "reserved_label_efficiency.pdf",
    bbox_inches="tight"
)

plt.close(fig)

# =====================================
# FIGURE 3: Qualitative comparison
# =====================================

fig, axes = plt.subplots(
    2,7, figsize=(16,5.2),
    constrained_layout=True
)

for i, case in enumerate(CASES):

    with np.load(DATA / f"{case}.npz") as f:
        ct = f["ct"]
        target = f["target"] > 0

    # Same reference-selected slice for all models.
    z = int(np.argmax(
        target.sum(axis=(1,2))
    ))

    for ax in axes[i]:

        ax.imshow(
            ct[z], cmap="gray",
            vmin=0, vmax=1
        )
        ax.axis("off")

    axes[i,0].set_title(
        f"{case[-3:]} | Slice {z}"
    )

    axes[i,1].imshow(
        np.ma.masked_where(
            ~target[z], target[z]
        ),
        cmap="Greens", vmin=0, vmax=1,
        alpha=0.65
    )

    axes[i,1].set_title("Reference")

    for j, method in enumerate(order, 2):

        with np.load(
            OUT / "Predictions" /
            f"{method}_6cases_{case}.npz"
        ) as f:
            pred = f["prediction"] > 0

        axes[i,j].imshow(
            np.ma.masked_where(
                ~pred[z], pred[z]
            ),
            cmap="autumn", vmin=0, vmax=1,
            alpha=0.65
        )

        record = next(
            r for r in rows
            if r["method"] == method
            and r["labeled_cases"] == 6
            and r["case"] == case
        )

        axes[i,j].set_title(
            f"{labels[j-2]}\n"
            f"Volume Dice={record['dice']:.3f}"
        )

fig.savefig(
    OUT / "reserved_segmentation_comparison.png",
    dpi=600, bbox_inches="tight"
)

fig.savefig(
    OUT / "reserved_segmentation_comparison.pdf",
    bbox_inches="tight"
)

plt.close(fig)

summary = {
    "models_evaluated": 17,
    "reserved_cases": CASES,
    "model_case_evaluations": len(rows),
    "training_performed": False,
    "threshold_tuning_performed": False,
    "runtime_seconds":
        time.perf_counter()-start_all,
    "scope": "COVID supporting experiment",
    "limitations": manifest["limitations"]
}

(OUT / "summary.json").write_text(
    json.dumps(summary, indent=2),
    encoding="utf-8"
)

print("\nFULL-BUDGET RESERVED-CASE RESULTS")

for row in full:

    print(
        row["method"],
        "Dice:", round(row["mean_dice"],4),
        "IoU:", round(row["mean_iou"],4),
        "Burden error:",
        round(row["mean_absolute_burden_error_pp"],4)
    )

print("\nRESERVED LABEL-EFFICIENCY RESULTS")

for row in sorted(
    aggregate,
    key=lambda r: (
        r["labeled_cases"], r["method"]
    )
):

    print(
        row["labeled_cases"],
        row["method"],
        round(row["mean_dice"],4)
    )

print("\nFINAL 3D RESERVED EVALUATION COMPLETE")
print(json.dumps(summary, indent=2))
print("Saved:", OUT)

