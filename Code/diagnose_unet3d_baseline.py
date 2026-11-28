from pathlib import Path
import numpy as np
import json
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]

RUN = ROOT / "Experiments" / (
    "unet3d_baseline_seed42_20261126_193943_513807"
)

DATA = ROOT / "Processed_Data/CoronaCases128"

OUT = ROOT / "Results" / (
    "unet3d_baseline_seed42_diagnostics"
)

OUT.mkdir(parents=True, exist_ok=True)

cases = ["coronacases_007", "coronacases_008"]

rows = []

fig, axes = plt.subplots(
    2, 4, figsize=(12, 6.5),
    constrained_layout=True
)

for i, case in enumerate(cases):

    with np.load(DATA / f"{case}.npz") as f:
        ct = f["ct"]
        target = f["target"] > 0
        lung = f["lung"] > 0

    with np.load(
        RUN / f"{case}_prediction.npz"
    ) as f:
        pred = f["prediction"] > 0

    assert ct.shape == target.shape
    assert pred.shape == target.shape
    assert lung.shape == target.shape

    tp = int(np.count_nonzero(pred & target))
    fp = int(np.count_nonzero(pred & ~target))
    fn = int(np.count_nonzero(~pred & target))

    predicted = int(pred.sum())
    reference = int(target.sum())

    outside = int(
        np.count_nonzero(pred & ~lung)
    )

    row = {
        "case": case,
        "reference_voxels": reference,
        "predicted_voxels": predicted,
        "prediction_reference_ratio":
            predicted / max(reference, 1),
        "true_positive": tp,
        "false_positive": fp,
        "false_negative": fn,
        "dice": 2*tp / max(2*tp+fp+fn, 1),
        "precision": tp / max(tp+fp, 1),
        "recall": tp / max(tp+fn, 1),
        "outside_lung_percent":
            100*outside / max(predicted, 1)
    }

    rows.append(row)

    print(json.dumps(row, indent=2))

    # Deterministic slice selection:
    # maximum reference lesion area.
    z = int(np.argmax(
        target.sum(axis=(1, 2))
    ))

    for ax in axes[i]:
        ax.imshow(
            ct[z], cmap="gray",
            vmin=0, vmax=1
        )
        ax.axis("off")

    axes[i, 0].set_title(
        f"{case[-3:]} | Slice {z}"
    )

    axes[i, 1].imshow(
        np.ma.masked_where(
            ~target[z], target[z]
        ),
        cmap="Greens",
        vmin=0, vmax=1,
        alpha=0.65
    )

    axes[i, 1].set_title("Reference")

    axes[i, 2].imshow(
        np.ma.masked_where(
            ~pred[z], pred[z]
        ),
        cmap="autumn",
        vmin=0, vmax=1,
        alpha=0.65
    )

    axes[i, 2].set_title("3D U-Net")

    error = np.zeros(
        (*target[z].shape, 4),
        dtype=np.float32
    )

    error[pred[z] & target[z]] = [
        0.1, 0.8, 0.2, 0.7
    ]

    error[pred[z] & ~target[z]] = [
        1.0, 0.1, 0.1, 0.7
    ]

    error[~pred[z] & target[z]] = [
        0.1, 0.5, 1.0, 0.7
    ]

    axes[i, 3].imshow(error)

    axes[i, 3].set_title(
        f"Errors | Dice={row['dice']:.3f}"
    )

from matplotlib.patches import Patch

fig.legend(
    handles=[
        Patch(color="#1acc33", label="True positive"),
        Patch(color="#ff1919", label="False positive"),
        Patch(color="#1980ff", label="False negative")
    ],
    loc="outside lower center",
    ncol=3,
    frameon=False
)

fig.savefig(
    OUT / "3d_baseline_error_analysis.png",
    dpi=600, bbox_inches="tight"
)

fig.savefig(
    OUT / "3d_baseline_error_analysis.pdf",
    bbox_inches="tight"
)

plt.close(fig)

with (OUT / "error_metrics.csv").open(
    "w", newline="", encoding="utf-8"
) as f:
    writer = csv.DictWriter(
        f, fieldnames=list(rows[0])
    )
    writer.writeheader()
    writer.writerows(rows)

print("\n3D BASELINE DIAGNOSTICS COMPLETE")
print("Saved:", OUT)

