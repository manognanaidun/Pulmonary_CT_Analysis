import csv
import json
from pathlib import Path

import numpy as np
import torch
from compact_unet_leaky import CompactUNet

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "Processed_Data/CoronaCases128"
OUT = ROOT / "Results/three_seed_validation"
OUT.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(4)

methods = {
    "baseline": ["ct"],
    "lung_context": ["ct", "lung"],
    "lung_distance": ["ct", "lung", "distance"]
}

jobs = []
for method, keys in methods.items():
    for seed in (42, 43, 44):
        pattern = (
            f"{method}_leaky_trial_*" if seed == 42
            else f"{method}_leaky_seed{seed}_trial_*"
        )
        matches = [
            p for p in (ROOT / "Experiments").glob(pattern)
            if (p / "best_model.pt").is_file()
        ]
        if len(matches) != 1:
            raise RuntimeError(
                f"{method}, seed {seed}: found {len(matches)} runs; "
                "refusing to select one automatically."
            )
        jobs.append((method, keys, seed, matches[0]))

records = []
run_records = []
reference_split = None

for method, keys, seed, run in jobs:
    checkpoint = torch.load(
        run / "best_model.pt", map_location="cpu", weights_only=True
    )
    if checkpoint["seed"] != seed:
        raise RuntimeError("Checkpoint seed mismatch.")
    if checkpoint["in_channels"] != len(keys):
        raise RuntimeError("Input channel mismatch.")

    split = checkpoint["split"]
    if reference_split is None:
        reference_split = split
    elif split != reference_split:
        raise RuntimeError("Checkpoint splits differ.")

    if set(split["train"]) & set(split["validation"]):
        raise RuntimeError("Training/validation case overlap.")
    if set(split["reserved"]) & (
        set(split["train"]) | set(split["validation"])
    ):
        raise RuntimeError("Reserved-case overlap.")

    model = CompactUNet(in_channels=len(keys), base=checkpoint["base"])
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    scores = []

    for case in split["validation"]:
        with np.load(DATA / f"{case}.npz", allow_pickle=False) as d:
            x = np.stack([d[k] for k in keys], axis=1).astype(np.float32)
            target = d["target"] > 0

        tp = predicted = reference = 0
        with torch.inference_mode():
            for start in range(0, len(x), 8):
                batch = torch.from_numpy(
                    np.ascontiguousarray(x[start:start+8])
                )
                probability = torch.sigmoid(model(batch))[:, 0]
                if not torch.isfinite(probability).all():
                    raise RuntimeError("Non-finite prediction.")
                prediction = probability.numpy() >= 0.5
                truth = target[start:start+8]
                tp += int((prediction & truth).sum())
                predicted += int(prediction.sum())
                reference += int(truth.sum())

        denominator = predicted + reference
        dice = 2 * tp / denominator if denominator else 1.0
        scores.append(dice)
        records.append({
            "method": method,
            "seed": seed,
            "case": case,
            "selected_epoch": checkpoint["epoch"],
            "dice": dice,
            "precision": tp / predicted if predicted else 0.0,
            "recall": tp / reference if reference else 0.0,
            "predicted_voxels": predicted,
            "reference_voxels": reference,
            "run_folder": run.name
        })

    mean = float(np.mean(scores))
    if not np.isclose(
        mean, checkpoint["validation_case_mean_dice"], atol=1e-6
    ):
        raise RuntimeError(f"Metric mismatch: {method}, seed {seed}")

    run_records.append({
        "method": method,
        "seed": seed,
        "selected_epoch": checkpoint["epoch"],
        "validation_case_mean_dice": mean,
        "run_folder": run.name
    })
    print(f"{method} | seed {seed} | reproduced Dice={mean:.6f}",
          flush=True)

summary = []
for method in methods:
    values = [
        r["validation_case_mean_dice"]
        for r in run_records if r["method"] == method
    ]
    summary.append({
        "method": method,
        "seeds": len(values),
        "mean_validation_dice": float(np.mean(values)),
        "sample_sd_across_seeds": float(np.std(values, ddof=1))
    })

for filename, rows in [
    ("per_case_metrics.csv", records),
    ("per_run_metrics.csv", run_records),
    ("three_seed_summary.csv", summary)
]:
    with (OUT / filename).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

notes = {
    "threshold": 0.5,
    "grid": "128x128 in-plane; all validation slices",
    "checkpoint_selection": "Highest validation mean Dice within five epochs",
    "seeds": [42, 43, 44],
    "reserved_cases_evaluated": False,
    "limitations": [
        "Patient independence remains unverified",
        "Only two validation cases",
        "SD across seeds is not patient-level uncertainty",
        "Supplied reference lung masks",
        "COVID infection experiment, not contusion validation"
    ]
}
(OUT / "evaluation_notes.json").write_text(
    json.dumps(notes, indent=2), encoding="utf-8"
)

print("\nSUMMARY")
for row in summary:
    print(
        f"{row['method']}: "
        f"{row['mean_validation_dice']:.4f} +/- "
        f"{row['sample_sd_across_seeds']:.4f}"
    )
print("\nAll nine checkpoint metrics reproduced.")
print("Saved tables:", OUT)
