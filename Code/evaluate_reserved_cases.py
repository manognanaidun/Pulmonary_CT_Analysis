import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from compact_unet_leaky import CompactUNet

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "Processed_Data/CoronaCases128"
OUT = ROOT / "Results/heldout_cases"
OUT.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(4)

methods = {
    "baseline": ["ct"],
    "lung_context": ["ct", "lung"],
    "lung_distance": ["ct", "lung", "distance"]
}
reserved = ["coronacases_009", "coronacases_010"]
jobs = []
reference_split = None

# Validate all checkpoint metadata before evaluating reserved images.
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
            raise RuntimeError(f"Ambiguous/missing run: {method}, {seed}")

        path = matches[0] / "best_model.pt"
        checkpoint = torch.load(
            path, map_location="cpu", weights_only=True
        )
        split = checkpoint["split"]
        if reference_split is None:
            reference_split = split
        elif split != reference_split:
            raise RuntimeError("Checkpoint splits differ.")
        if checkpoint["seed"] != seed:
            raise RuntimeError("Seed mismatch.")
        if checkpoint["in_channels"] != len(keys):
            raise RuntimeError("Input-channel mismatch.")
        if sorted(split["reserved"]) != reserved:
            raise RuntimeError("Unexpected reserved cases.")
        if set(reserved) & (set(split["train"]) | set(split["validation"])):
            raise RuntimeError("Reserved-case overlap.")

        jobs.append((method, keys, seed, path, checkpoint))

protocol = {
    "methods": methods,
    "seeds": [42, 43, 44],
    "reserved_cases": reserved,
    "threshold": 0.5,
    "checkpoint_selection": "Best validation mean Dice within five epochs",
    "postprocessing": "None",
    "evaluation_grid": "128x128 in-plane, every source slice",
    "primary_metric": "Per-case volumetric Dice; equal mean across cases",
    "reporting": "All seeds; no selection by held-out performance",
    "scope": "COVID infection supporting experiment, not trauma validation",
    "limitations": [
        "Two held-out cases only",
        "Case-to-patient mapping not independently verified",
        "Reference lung masks supplied to anatomical-input models",
        "Physical units and acquisition incompletely verified"
    ],
    "checkpoints": [
        {
            "method": method,
            "seed": seed,
            "path": str(path),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()
        }
        for method, keys, seed, path, checkpoint in jobs
    ]
}
protocol_path = OUT / "evaluation_protocol.json"
if protocol_path.exists():
    existing = json.loads(protocol_path.read_text(encoding="utf-8"))
    if existing != protocol:
        raise RuntimeError("Existing held-out protocol differs.")
else:
    protocol_path.write_text(
        json.dumps(protocol, indent=2), encoding="utf-8"
    )

records = []
for method, keys, seed, path, checkpoint in jobs:
    model = CompactUNet(
        in_channels=len(keys), base=checkpoint["base"]
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    for case in reserved:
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
        union = predicted + reference - tp
        record = {
            "method": method,
            "seed": seed,
            "case": case,
            "selected_epoch": checkpoint["epoch"],
            "dice": 2*tp/denominator if denominator else 1.0,
            "iou": tp/union if union else 1.0,
            "precision": tp/predicted if predicted else 0.0,
            "recall": tp/reference if reference else 0.0,
            "predicted_voxels": predicted,
            "reference_voxels": reference,
            "relative_foreground_count_error":
                (predicted-reference)/reference if reference else None
        }
        records.append(record)
        print(
            f"{method} | seed {seed} | {case} | "
            f"Dice={record['dice']:.4f} | "
            f"precision={record['precision']:.4f} | "
            f"recall={record['recall']:.4f}",
            flush=True
        )

run_rows = []
for method in methods:
    for seed in (42, 43, 44):
        values = [
            r["dice"] for r in records
            if r["method"] == method and r["seed"] == seed
        ]
        run_rows.append({
            "method": method,
            "seed": seed,
            "heldout_case_mean_dice": float(np.mean(values))
        })

summary = []
for method in methods:
    values = [
        r["heldout_case_mean_dice"]
        for r in run_rows if r["method"] == method
    ]
    summary.append({
        "method": method,
        "mean_dice": float(np.mean(values)),
        "sample_sd_across_seeds": float(np.std(values, ddof=1))
    })

for filename, rows in [
    ("per_case_metrics.csv", records),
    ("per_seed_metrics.csv", run_rows),
    ("summary.csv", summary)
]:
    with (OUT / filename).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

print("\nHELD-OUT SUMMARY")
for row in summary:
    print(
        f"{row['method']}: {row['mean_dice']:.4f} +/- "
        f"{row['sample_sd_across_seeds']:.4f}"
    )
print("SD describes seed variability, not patient-level uncertainty.")
print("Saved protocol and results:", OUT)
