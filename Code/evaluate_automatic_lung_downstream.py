import csv
import hashlib
import json
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from compact_unet_leaky import CompactUNet

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "Processed_Data/CoronaCases128"
CASES = ("coronacases_007", "coronacases_008")
LUNG_RUN = ROOT / (
    "Experiments/automatic_lung_seed42_20261122_134735_904254"
)
torch.set_num_threads(4)


def load_model(path, channels):
    from torch.torch_version import TorchVersion
    with torch.serialization.safe_globals([TorchVersion]):
        state = torch.load(path, map_location="cpu", weights_only=True)
    if state["in_channels"] != channels:
        raise RuntimeError("Checkpoint channel mismatch")
    model = CompactUNet(in_channels=channels, base=state["base"])
    model.load_state_dict(state["model_state_dict"], strict=True)
    model.eval()
    return model, state


@torch.inference_mode()
def predict(model, arrays):
    probability = np.empty_like(arrays[0], dtype=np.float32)
    for start in range(0, len(probability), 8):
        batch = np.stack(
            [a[start:start+8] for a in arrays], axis=1
        ).astype(np.float32)
        output = torch.sigmoid(model(torch.from_numpy(
            np.ascontiguousarray(batch)
        )))[:, 0].numpy()
        if not np.isfinite(output).all():
            raise RuntimeError("Nonfinite model output")
        probability[start:start+len(output)] = output
    return probability


def dice(prediction, reference):
    denominator = int(prediction.sum()) + int(reference.sum())
    return (
        2 * int(np.count_nonzero(prediction & reference)) / denominator
        if denominator else 1.0
    )


lung_path = LUNG_RUN / "best_model.pt"
lung_model, lung_state = load_model(lung_path, 1)
if lung_state.get("task") != "lung_segmentation":
    raise RuntimeError("Wrong lung checkpoint task")
if lung_state["config"]["validation_cases"] != list(CASES):
    raise RuntimeError("Unexpected lung-model validation cases")

expected_lung = json.loads(
    (LUNG_RUN / "best_validation_metrics.json").read_text(
        encoding="utf-8"
    )
)

with (ROOT / "checkpoint_manifest.csv").open(
    encoding="utf-8-sig", newline=""
) as f:
    entries = [
        r for r in csv.DictReader(f)
        if r["method"] == "lung_context" and int(r["seed"]) == 42
        and r["relative_path"].replace("\\", "/").endswith(
            "/best_model.pt"
        )
    ]
if len(entries) != 1:
    raise RuntimeError("Missing/ambiguous infection checkpoint")

infection_path = ROOT / entries[0]["relative_path"].replace("\\", "/")
infection_hash = hashlib.sha256(infection_path.read_bytes()).hexdigest()
if infection_hash.lower() != entries[0]["sha256"].lower():
    raise RuntimeError("Infection checkpoint hash mismatch")
infection_model, infection_state = load_model(infection_path, 2)

with (ROOT / "Results/three_seed_validation/per_case_metrics.csv").open(
    encoding="utf-8-sig", newline=""
) as f:
    frozen_metrics = list(csv.DictReader(f))

OUT = ROOT / "Results" / (
    "automatic_lung_downstream_" +
    datetime.now().strftime("%Y%m%d_%H%M%S_%f")
)
OUT.mkdir(parents=True, exist_ok=False)
rows = []

for case in CASES:
    with np.load(DATA / f"{case}.npz", allow_pickle=False) as data:
        ct = data["ct"].astype(np.float32)
        supplied_lung = data["lung"] > 0
        infection_reference = data["target"] > 0

    # Automatic predictions depend on CT only.
    lung_probability = predict(lung_model, [ct])
    automatic_lung = lung_probability >= 0.5

    observed_lung_dice = dice(automatic_lung, supplied_lung)
    expected = [r for r in expected_lung if r["case"] == case]
    if len(expected) != 1 or not np.isclose(
        observed_lung_dice, expected[0]["dice"], atol=1e-8, rtol=0
    ):
        raise RuntimeError("Lung checkpoint metric did not reproduce")

    supplied_probability = predict(
        infection_model, [ct, supplied_lung.astype(np.float32)]
    )
    automatic_probability = predict(
        infection_model, [ct, automatic_lung.astype(np.float32)]
    )
    supplied_prediction = supplied_probability >= 0.5
    automatic_prediction = automatic_probability >= 0.5

    supplied_dice = dice(supplied_prediction, infection_reference)
    automatic_dice = dice(automatic_prediction, infection_reference)

    expected = [
        r for r in frozen_metrics
        if r["case"] == case and r["method"] == "lung_context"
        and int(r["seed"]) == 42
    ]
    if len(expected) != 1 or not np.isclose(
        supplied_dice, float(expected[0]["dice"]), atol=1e-8, rtol=0
    ):
        raise RuntimeError("Frozen supplied-mask score did not reproduce")

    infection_count = int(infection_reference.sum())
    coverage = (
        100 * int(np.count_nonzero(
            infection_reference & automatic_lung
        )) / infection_count if infection_count else None
    )

    row = {
        "case": case,
        "automatic_lung_dice": observed_lung_dice,
        "reference_infection_covered_by_automatic_lung_percent": coverage,
        "supplied_lung_infection_dice": supplied_dice,
        "automatic_lung_infection_dice": automatic_dice,
        "infection_dice_change": automatic_dice - supplied_dice,
    }
    rows.append(row)
    print(json.dumps(row), flush=True)

    np.savez_compressed(
        OUT / f"{case}_predictions.npz",
        automatic_lung_probability=lung_probability,
        automatic_lung=automatic_lung.astype(np.uint8),
        supplied_lung_infection_probability=supplied_probability,
        automatic_lung_infection_probability=automatic_probability,
    )

    lung_slices = np.flatnonzero(supplied_lung.any(axis=(1, 2)))
    selected = [
        int(lung_slices[int(q * (len(lung_slices)-1))])
        for q in (0.25, 0.5, 0.75)
    ]
    fig, axes = plt.subplots(3, 4, figsize=(12, 9))
    for row_index, z in enumerate(selected):
        for ax in axes[row_index]:
            ax.imshow(ct[z], cmap="gray", vmin=0, vmax=1)
            ax.axis("off")

        for mask, color, ax in (
            (supplied_lung[z], "cyan", axes[row_index, 1]),
            (automatic_lung[z], "lime", axes[row_index, 1]),
        ):
            if mask.any() and not mask.all():
                ax.contour(
                    mask.astype(float), levels=[0.5],
                    colors=[color], linewidths=0.7
                )

        for col, prediction in (
            (2, supplied_prediction[z]),
            (3, automatic_prediction[z]),
        ):
            axes[row_index, col].imshow(
                np.ma.masked_where(~prediction, prediction),
                cmap="autumn", vmin=0, vmax=1, alpha=0.45
            )

        titles = [
            f"CT | slice {z}",
            "Lung: supplied cyan / auto green",
            "Infection: supplied lung",
            "Infection: automatic lung",
        ]
        for ax, title in zip(axes[row_index], titles):
            ax.set_title(title, fontsize=9)

    fig.suptitle(
        f"{case} | automatic-lung downstream check\n"
        "COVID validation experiment; predictions on 128x128 grid"
    )
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(OUT / f"{case}_comparison.png", dpi=180)
    plt.close(fig)

with (OUT / "per_case_metrics.csv").open(
    "w", newline="", encoding="utf-8"
) as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)

summary = {
    key: float(np.mean([r[key] for r in rows]))
    for key in (
        "automatic_lung_dice",
        "supplied_lung_infection_dice",
        "automatic_lung_infection_dice",
        "infection_dice_change",
    )
}
summary.update({
    "lung_checkpoint_epoch": lung_state["epoch"],
    "lung_checkpoint_sha256": hashlib.sha256(
        lung_path.read_bytes()
    ).hexdigest(),
    "infection_checkpoint_sha256": infection_hash,
    "evaluation_grid": "128x128, every slice",
    "postprocessing": "None",
    "thresholds": {"lung": 0.5, "infection": 0.5},
    "heldout_cases_accessed": False,
    "limitations": [
        "Two validation cases and one lung/infection seed",
        "Infection model trained using supplied rather than automatic masks",
        "Lung model selected using these same validation cases",
        "No independent performance estimate for the automatic pipeline",
        "COVID supporting experiment, not trauma validation",
    ],
})
(OUT / "summary.json").write_text(
    json.dumps(summary, indent=2), encoding="utf-8"
)
print("\nSUMMARY")
print(json.dumps(summary, indent=2))
print("Saved:", OUT)
