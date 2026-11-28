import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from compact_unet import CompactUNet

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "Experiments/baseline_trial_20261120_205204_123606"
DATA = ROOT / "Processed_Data/CoronaCases128"
OUT = RUN / "validation_inspection"
OUT.mkdir(exist_ok=True)
torch.set_num_threads(4)

checkpoint = torch.load(
    RUN / "best_model.pt", map_location="cpu", weights_only=True
)
model = CompactUNet(
    in_channels=checkpoint["in_channels"], base=checkpoint["base"]
)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

print("Checkpoint epoch:", checkpoint["epoch"], flush=True)
records = []

for case in checkpoint["split"]["validation"]:
    with np.load(DATA / f"{case}.npz", allow_pickle=False) as data:
        ct = data["ct"]
        target = data["target"] > 0

    probabilities = []
    with torch.inference_mode():
        for start in range(0, len(ct), 8):
            x = torch.from_numpy(
                np.ascontiguousarray(ct[start:start+8, None])
            ).float()
            probabilities.append(
                torch.sigmoid(model(x))[:, 0].numpy()
            )

    probability = np.concatenate(probabilities)
    prediction = probability >= 0.5
    intersection = int(np.count_nonzero(prediction & target))
    predicted = int(prediction.sum())
    reference = int(target.sum())
    denominator = predicted + reference

    record = {
        "case": case,
        "dice": 2 * intersection / denominator if denominator else 1.0,
        "precision": intersection / predicted if predicted else 0.0,
        "recall": intersection / reference if reference else 0.0,
        "predicted_voxels": predicted,
        "reference_voxels": reference,
        "probability_min": float(probability.min()),
        "probability_max": float(probability.max())
    }
    records.append(record)
    print(record, flush=True)

    positive = np.flatnonzero(target.sum(axis=(1, 2)))
    if not len(positive):
        raise RuntimeError(f"{case}: no reference-positive slices.")

    selected = positive[
        [len(positive)//4, len(positive)//2, 3*len(positive)//4]
    ]
    fig, axes = plt.subplots(3, 4, figsize=(12, 9))
    for row, z in enumerate(selected):
        panels = [
            (ct[z], "CT", "gray"),
            (target[z], "Reference infection", "gray"),
            (probability[z], "Predicted probability", "viridis"),
            (prediction[z], "Prediction at 0.5", "gray")
        ]
        for ax, (array, title, cmap) in zip(axes[row], panels):
            ax.imshow(array, cmap=cmap, vmin=0, vmax=1)
            ax.set_title(f"{title}\nslice {z}", fontsize=9)
            ax.axis("off")
    fig.suptitle(
        f"{case} | validation Dice {record['dice']:.3f}\n"
        "COVID infection baseline - not hemorrhage validation"
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(OUT / f"{case}_predictions.png", dpi=160)
    plt.close(fig)

with (OUT / "metrics.csv").open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=list(records[0]))
    writer.writeheader()
    writer.writerows(records)

mean_dice = float(np.mean([r["dice"] for r in records]))
print("\nRecomputed validation case-mean Dice:", mean_dice)
if not np.isclose(
    mean_dice, checkpoint["validation_case_mean_dice"], atol=1e-6
):
    raise RuntimeError("Recomputed score differs from saved checkpoint.")
print("Checkpoint metric reproduced.")
print("Figures use reference-positive slices for illustration only.")
print("Metrics include every slice of each validation case.")
print("Saved to:", OUT)
