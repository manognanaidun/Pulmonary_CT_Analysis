from pathlib import Path
from datetime import datetime
import json
import csv
import time

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from compact_swin3d import CompactSwin3D

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "Processed_Data/CoronaCases128"

RUN = ROOT / "Experiments" / (
    "swin3d_supervised_anatomy_seed42_20261126_212901_220502"
)

OUT = ROOT / "Results" / (
    "swin3d_supervised_anatomy_threshold_overlap_" +
    datetime.now().strftime("%Y%m%d_%H%M%S_%f")
)

OUT.mkdir(parents=True, exist_ok=False)

torch.set_num_threads(4)

PATCH = (32, 64, 64)
THRESHOLDS = np.arange(0.50, 0.951, 0.025)
CASES = ["coronacases_007", "coronacases_008"]

model = CompactSwin3D(in_channels=3, dim=16)

checkpoint = torch.load(
    RUN / "best_model.pt",
    map_location="cpu",
    weights_only=True
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.eval()

print("Loaded checkpoint epoch:",
      checkpoint["epoch"], flush=True)


def starts(length, size, stride):
    positions = list(
        range(0, length-size+1, stride)
    )

    if positions[-1] != length-size:
        positions.append(length-size)

    return positions


def gaussian_weights():

    coordinates = np.meshgrid(
        *[
            np.linspace(-1, 1, p)
            for p in PATCH
        ],
        indexing="ij"
    )

    radius = sum(c*c for c in coordinates)

    weights = np.exp(
        -radius / (2*0.4**2)
    )

    weights /= weights.max()

    return np.maximum(
        weights, 0.001
    ).astype(np.float32)


@torch.inference_mode()
def infer(ct, overlap):

    spatial_shape = ct.shape[1:]

    stride = tuple(
        p//2 if overlap else p
        for p in PATCH
    )

    weights = (
        gaussian_weights()
        if overlap else
        np.ones(PATCH, dtype=np.float32)
    )

    total = np.zeros(
        spatial_shape, dtype=np.float32
    )

    denominator = np.zeros_like(total)

    positions = [
        starts(s, p, st)
        for s, p, st in zip(
            spatial_shape, PATCH, stride
        )
    ]

    count = 0

    n = int(np.prod(
        [len(p) for p in positions]
    ))

    for z in positions[0]:
        for y in positions[1]:
            for x in positions[2]:

                region = (
                    slice(z, z+PATCH[0]),
                    slice(y, y+PATCH[1]),
                    slice(x, x+PATCH[2])
                )

                tensor = torch.from_numpy(
                    ct[(slice(None),) + region].copy()
                )[None]

                prob = torch.sigmoid(
                    model(tensor)
                )[0, 0].numpy()

                total[region] += prob * weights
                denominator[region] += weights

                count += 1

                if count % 50 == 0 or count == n:
                    print(
                        f"  Patches: {count}/{n}",
                        flush=True
                    )

    assert np.all(denominator > 0)

    return total / denominator


def metrics(pred, target, lung):

    tp = int(np.count_nonzero(pred & target))
    fp = int(np.count_nonzero(pred & ~target))
    fn = int(np.count_nonzero(~pred & target))

    predicted = int(pred.sum())
    reference = int(target.sum())

    return {
        "dice": 2*tp/max(2*tp+fp+fn, 1),
        "precision": tp/max(tp+fp, 1),
        "recall": tp/max(tp+fn, 1),
        "predicted_voxels": predicted,
        "reference_voxels": reference,
        "prediction_reference_ratio":
            predicted/max(reference, 1),
        "outside_lung_percent":
            100*np.count_nonzero(pred & ~lung)
            / max(predicted, 1)
    }


rows = []
start_time = time.perf_counter()

for case in CASES:

    with np.load(DATA / f"{case}.npz") as f:
        ct = f["ct"].astype(np.float32)
        target = f["target"] > 0
        lung = f["lung"] > 0
        distance = f["distance"].astype(np.float32)

    ct = np.stack(
        [ct, lung.astype(np.float32), distance],
        axis=0
    )

    for overlap in (False, True):

        method = (
            "overlap_gaussian"
            if overlap else
            "original"
        )

        print(
            f"\n{case} | {method}",
            flush=True
        )

        prob = infer(ct, overlap)

        np.savez_compressed(
            OUT / f"{case}_{method}_probability.npz",
            probability=prob
        )

        if not overlap:

            with np.load(
                RUN / f"{case}_prediction.npz"
            ) as f:
                previous = f["prediction"] > 0

            agreement = float(
                np.mean(previous == (prob >= 0.5))
            )

            print(
                "Original prediction agreement:",
                agreement, flush=True
            )

            if agreement < 0.9999:
                raise RuntimeError(
                    "Original inference reproduction failed"
                )

        for threshold in THRESHOLDS:

            threshold = round(float(threshold), 3)

            pred = prob >= threshold

            row = {
                "case": case,
                "method": method,
                "threshold": threshold,
                **metrics(pred, target, lung)
            }

            rows.append(row)


with (OUT / "per_case_metrics.csv").open(
    "w", newline="", encoding="utf-8"
) as f:

    writer = csv.DictWriter(
        f, fieldnames=list(rows[0])
    )

    writer.writeheader()
    writer.writerows(rows)


aggregate = []

for method in ("original", "overlap_gaussian"):

    for threshold in THRESHOLDS:

        threshold = round(float(threshold), 3)

        selected = [
            r for r in rows
            if r["method"] == method
            and r["threshold"] == threshold
        ]

        aggregate.append({
            "method": method,
            "threshold": threshold,
            "mean_dice": float(np.mean(
                [r["dice"] for r in selected]
            )),
            "mean_precision": float(np.mean(
                [r["precision"] for r in selected]
            )),
            "mean_recall": float(np.mean(
                [r["recall"] for r in selected]
            ))
        })


with (OUT / "threshold_summary.csv").open(
    "w", newline="", encoding="utf-8"
) as f:

    writer = csv.DictWriter(
        f, fieldnames=list(aggregate[0])
    )

    writer.writeheader()
    writer.writerows(aggregate)


best = max(
    aggregate,
    key=lambda r: r["mean_dice"]
)

print("\nBEST VALIDATION CONFIGURATION")
print(json.dumps(best, indent=2))

print("\nFIXED THRESHOLD COMPARISON")

for row in aggregate:
    if row["threshold"] == 0.5:
        print(json.dumps(row))


plt.rcParams.update({
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42
})

fig, axes = plt.subplots(
    1, 3, figsize=(11, 3.6),
    constrained_layout=True
)

for method, color in [
    ("original", "#3976A8"),
    ("overlap_gaussian", "#D47B42")
]:

    selected = [
        r for r in aggregate
        if r["method"] == method
    ]

    x = [r["threshold"] for r in selected]

    for ax, key, title in zip(
        axes,
        ["mean_dice",
         "mean_precision",
         "mean_recall"],
        ["Dice", "Precision", "Recall"]
    ):

        ax.plot(
            x,
            [r[key] for r in selected],
            marker="o",
            markersize=3,
            color=color,
            label=method.replace("_", " ")
        )

        ax.set_xlabel("Probability threshold")
        ax.set_ylabel(title)
        ax.set_ylim(0, 1.02)
        ax.grid(alpha=0.15)

for ax, letter in zip(axes, "ABC"):
    ax.text(
        -0.12, 1.06, letter,
        transform=ax.transAxes,
        fontsize=12, fontweight="bold"
    )

axes[0].legend(frameon=False, fontsize=8)

fig.savefig(
    OUT / "threshold_overlap_analysis.png",
    dpi=600, bbox_inches="tight"
)

fig.savefig(
    OUT / "threshold_overlap_analysis.pdf",
    bbox_inches="tight"
)

plt.close(fig)

summary = {
    "checkpoint_epoch": checkpoint["epoch"],
    "best_validation_configuration": best,
    "cases": CASES,
    "runtime_seconds":
        time.perf_counter()-start_time,
    "reserved_cases_accessed": False,
    "scope": "COVID supporting experiment",
    "limitation":
        "Threshold and inference method selected "
        "on the same validation cases; "
        "not an independent performance estimate."
}

(OUT / "summary.json").write_text(
    json.dumps(summary, indent=2),
    encoding="utf-8"
)

print("\n3D SWIN THRESHOLD ANALYSIS COMPLETE")
print(json.dumps(summary, indent=2))
print("Saved:", OUT)

