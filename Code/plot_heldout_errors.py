import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from compact_unet_leaky import CompactUNet

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "Processed_Data/CoronaCases128"
OUT = ROOT / "Results/final_comparison"
OUT.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(4)

runs = [
    ("CT", ["ct"], "baseline_leaky_trial_20261120_225949_196800"),
    ("CT + reference lung", ["ct", "lung"],
     "lung_context_leaky_trial_20261120_230918_359744"),
    ("CT + lung + distance", ["ct", "lung", "distance"],
     "lung_distance_leaky_trial_20261120_232733_595793")
]

with (ROOT / "Results/heldout_cases/per_case_metrics.csv").open(
    encoding="utf-8-sig", newline=""
) as f:
    saved_metrics = list(csv.DictReader(f))

method_ids = ["baseline", "lung_context", "lung_distance"]

for case in ("coronacases_009", "coronacases_010"):
    with np.load(DATA / f"{case}.npz", allow_pickle=False) as d:
        arrays = {k: d[k] for k in ("ct", "lung", "distance", "target")}

    target = arrays["target"] > 0
    predictions = []
    dice_scores = []

    for method_id, (name, keys, folder) in zip(method_ids, runs):
        checkpoint = torch.load(
            ROOT / "Experiments" / folder / "best_model.pt",
            map_location="cpu", weights_only=True
        )
        if checkpoint["seed"] != 42:
            raise RuntimeError("Unexpected seed.")
        model = CompactUNet(in_channels=len(keys), base=8)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()

        x = np.stack([arrays[k] for k in keys], axis=1).astype(np.float32)
        batches = []
        with torch.inference_mode():
            for start in range(0, len(x), 8):
                batch = torch.from_numpy(
                    np.ascontiguousarray(x[start:start+8])
                )
                batches.append(
                    (torch.sigmoid(model(batch))[:, 0] >= 0.5).numpy()
                )
        prediction = np.concatenate(batches)
        denominator = int(prediction.sum() + target.sum())
        dice = (
            2 * int((prediction & target).sum()) / denominator
            if denominator else 1.0
        )
        expected = [
            r for r in saved_metrics
            if r["method"] == method_id
            and int(r["seed"]) == 42 and r["case"] == case
        ]
        if len(expected) != 1 or not np.isclose(
            dice, float(expected[0]["dice"]), atol=1e-6
        ):
            raise RuntimeError("Figure prediction differs from saved metric.")

        predictions.append(prediction)
        dice_scores.append(dice)

    # Fixed relative positions among reference-positive slices.
    positive = np.flatnonzero(target.sum(axis=(1, 2)))
    if not len(positive):
        raise RuntimeError("No reference-positive slices.")
    selected = positive[
        [len(positive)//4, len(positive)//2, 3*len(positive)//4]
    ]

    fig, axes = plt.subplots(3, 5, figsize=(14, 9))
    for row, z in enumerate(selected):
        axes[row, 0].imshow(arrays["ct"][z], cmap="gray", vmin=0, vmax=1)
        axes[row, 1].imshow(target[z], cmap="gray", vmin=0, vmax=1)

        for column, prediction in enumerate(predictions, 2):
            # TP green; FP red; FN blue; remaining background black.
            rgb = np.zeros((*target[z].shape, 3), dtype=np.float32)
            rgb[prediction[z] & target[z]] = [0, 0.8, 0]
            rgb[prediction[z] & ~target[z]] = [1, 0, 0]
            rgb[~prediction[z] & target[z]] = [0.2, 0.4, 1]
            axes[row, column].imshow(rgb)

        titles = ["CT", "Reference infection"] + [
            f"{name}\ncase Dice={dice:.3f}"
            for (name, _, _), dice in zip(runs, dice_scores)
        ]
        for ax, title in zip(axes[row], titles):
            ax.set_title(title, fontsize=9)
            ax.axis("off")
        axes[row, 0].set_title(f"CT | slice {z}", fontsize=9)

    fig.suptitle(
        f"{case} | held-out predictions | seed 42 | threshold 0.5\n"
        "Green: true positive   Red: false positive   Blue: false negative",
        fontsize=12
    )
    fig.text(
        0.5, 0.015,
        "COVID supporting experiment; reference lung masks. "
        "Illustrated slices selected by a fixed rule, not model performance.",
        ha="center", fontsize=8
    )
    fig.tight_layout(rect=[0, 0.05, 1, 0.92])
    path = OUT / f"{case}_heldout_errors_seed42.png"
    fig.savefig(path, dpi=220)
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)
    print("Saved:", path, flush=True)

print("Both figure predictions reproduce the saved held-out scores.")
