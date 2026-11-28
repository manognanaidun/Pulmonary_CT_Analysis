import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from compact_unet_leaky import CompactUNet

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "Processed_Data/CoronaCases128"
OUT = ROOT / "Results/leaky_validation_comparison"
OUT.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(4)

runs = [
    ("CT", ["ct"],
     "baseline_leaky_trial_20261120_225949_196800"),
    ("CT + lung", ["ct", "lung"],
     "lung_context_leaky_trial_20261120_230918_359744"),
    ("CT + lung + distance", ["ct", "lung", "distance"],
     "lung_distance_leaky_trial_20261120_232733_595793")
]

records = []
predictions = {}
split_reference = None
fig, axes = plt.subplots(1, 2, figsize=(10, 4))

for name, keys, folder in runs:
    run = ROOT / "Experiments" / folder
    checkpoint = torch.load(
        run / "best_model.pt", map_location="cpu", weights_only=True
    )
    if split_reference is None:
        split_reference = checkpoint["split"]
    elif checkpoint["split"] != split_reference:
        raise RuntimeError("Run splits differ.")

    if checkpoint["in_channels"] != len(keys):
        raise RuntimeError("Input channel mismatch.")

    model = CompactUNet(in_channels=len(keys), base=8)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    case_scores = []

    for case in checkpoint["split"]["validation"]:
        with np.load(DATA / f"{case}.npz", allow_pickle=False) as d:
            x = np.stack([d[k] for k in keys], axis=1).astype(np.float32)
            target = d["target"] > 0

        outputs = []
        with torch.inference_mode():
            for start in range(0, len(x), 8):
                batch = torch.from_numpy(
                    np.ascontiguousarray(x[start:start+8])
                )
                outputs.append(
                    torch.sigmoid(model(batch))[:, 0].numpy()
                )
        probability = np.concatenate(outputs)
        if not np.isfinite(probability).all():
            raise RuntimeError("Non-finite probabilities.")
        prediction = probability >= 0.5
        predictions[(name, case)] = prediction

        tp = int((prediction & target).sum())
        predicted = int(prediction.sum())
        reference = int(target.sum())
        dice = 2 * tp / (predicted + reference)
        case_scores.append(dice)

        record = {
            "model": name,
            "case": case,
            "selected_epoch": checkpoint["epoch"],
            "dice": dice,
            "precision": tp / predicted if predicted else 0.0,
            "recall": tp / reference if reference else 0.0,
            "predicted_voxels": predicted,
            "reference_voxels": reference,
            "relative_foreground_count_error":
                (predicted - reference) / reference,
            "run": folder
        }
        records.append(record)
        print(
            f"{name} | {case} | Dice={dice:.4f} | "
            f"precision={record['precision']:.4f} | "
            f"recall={record['recall']:.4f}",
            flush=True
        )

    mean_dice = float(np.mean(case_scores))
    if not np.isclose(
        mean_dice, checkpoint["validation_case_mean_dice"], atol=1e-6
    ):
        raise RuntimeError(f"{name}: saved metric did not reproduce.")
    print(f"  Reproduced mean Dice: {mean_dice:.6f}", flush=True)

    with (run / "history.csv").open(encoding="utf-8-sig") as f:
        history = list(csv.DictReader(f))
    epochs = [int(r["epoch"]) for r in history]
    axes[0].plot(
        epochs, [float(r["train_loss"]) for r in history],
        marker="o", label=name
    )
    axes[1].plot(
        epochs, [float(r["validation_case_mean_dice"]) for r in history],
        marker="o", label=name
    )

for ax, title, ylabel in zip(
    axes,
    ["Training loss", "Validation case-mean Dice"],
    ["BCE + soft Dice loss", "Dice"]
):
    ax.set_title(title)
    ax.set_xlabel("Epoch")
    ax.set_ylabel(ylabel)
    ax.set_xticks(range(1, 6))
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

fig.tight_layout()
fig.savefig(OUT / "learning_curves.png", dpi=200)
plt.close(fig)

for case in split_reference["validation"]:
    with np.load(DATA / f"{case}.npz", allow_pickle=False) as d:
        ct = d["ct"]
        target = d["target"] > 0

    positive = np.flatnonzero(target.sum(axis=(1, 2)))
    selected = positive[
        [len(positive)//4, len(positive)//2, 3*len(positive)//4]
    ]
    fig, axes = plt.subplots(3, 5, figsize=(13, 8))

    for row, z in enumerate(selected):
        panels = [
            (ct[z], "CT"),
            (target[z], "Reference infection")
        ] + [
            (predictions[(name, case)][z], name)
            for name, _, _ in runs
        ]

        for ax, (array, title) in zip(axes[row], panels):
            ax.imshow(array, cmap="gray", vmin=0, vmax=1)
            ax.set_title(f"{title}\nslice {z}", fontsize=8)
            ax.axis("off")

    fig.suptitle(
        f"{case}: validation predictions at threshold 0.5\n"
        "COVID supporting experiment; supplied reference lung masks"
    )
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(OUT / f"{case}_comparison.png", dpi=180)
    plt.close(fig)

with (OUT / "per_case_metrics.csv").open(
    "w", newline="", encoding="utf-8"
) as f:
    writer = csv.DictWriter(f, fieldnames=list(records[0]))
    writer.writeheader()
    writer.writerows(records)

notes = {
    "evaluation_grid": "128x128 in-plane, all slices",
    "threshold": 0.5,
    "figure_selection": "Same reference-positive slice positions for every model",
    "physical_volume": "Not reported; spatial units remain unverified",
    "scope": "Development validation on COVID infection, not contusion",
    "reserved_cases_evaluated": False
}
(OUT / "evaluation_notes.json").write_text(
    json.dumps(notes, indent=2), encoding="utf-8"
)
print("\nSaved metrics, learning curves and comparison figures:", OUT)
