import csv
import hashlib
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from compact_unet_leaky import CompactUNet

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "Processed_Data/CoronaCases128"
OUT = ROOT / "Results" / (
    "validation_containment_" + datetime.now().strftime("%Y%m%d_%H%M%S")
)
CASES = ("coronacases_007", "coronacases_008")
METHODS = {
    "baseline": ["ct"],
    "lung_context": ["ct", "lung"],
    "lung_distance": ["ct", "lung", "distance"],
}
torch.set_num_threads(4)


def metrics(prediction, reference):
    tp = int(np.count_nonzero(prediction & reference))
    fp = int(np.count_nonzero(prediction & ~reference))
    fn = int(np.count_nonzero(~prediction & reference))
    return {
        "dice": 2 * tp / (2 * tp + fp + fn)
                if 2 * tp + fp + fn else 1.0,
        "iou": tp / (tp + fp + fn) if tp + fp + fn else 1.0,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
        "tp": tp, "fp": fp, "fn": fn,
    }


with (ROOT / "checkpoint_manifest.csv").open(
    encoding="utf-8-sig", newline=""
) as f:
    manifest = list(csv.DictReader(f))

jobs = []
for method, keys in METHODS.items():
    for seed in (42, 43, 44):
        matches = [
            r for r in manifest
            if r["method"] == method
            and int(r["seed"]) == seed
            and r["relative_path"].replace("\\", "/").endswith(
                "/best_model.pt"
            )
        ]
        if len(matches) != 1:
            raise RuntimeError(f"Missing/ambiguous checkpoint: {method}/{seed}")

        record = matches[0]
        path = ROOT / record["relative_path"].replace("\\", "/")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest.lower() != record["sha256"].lower():
            raise RuntimeError(f"Checkpoint hash mismatch: {path}")

        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if checkpoint["seed"] != seed:
            raise RuntimeError("Seed mismatch")
        if checkpoint["in_channels"] != len(keys):
            raise RuntimeError("Channel mismatch")
        if checkpoint["split"]["validation"] != list(CASES):
            raise RuntimeError("Unexpected validation split")
        jobs.append((method, keys, seed, checkpoint, digest))

OUT.mkdir(parents=True, exist_ok=False)
rows = []

for method, keys, seed, checkpoint, digest in jobs:
    model = CompactUNet(
        in_channels=len(keys), base=checkpoint["base"]
    )
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()

    for case in CASES:
        with np.load(DATA / f"{case}.npz", allow_pickle=False) as data:
            x = np.stack([data[k] for k in keys], axis=1).astype(np.float32)
            reference = data["target"] > 0
            lung = data["lung"] > 0

        prediction = np.empty(reference.shape, dtype=bool)
        with torch.inference_mode():
            for start in range(0, len(x), 8):
                batch = torch.from_numpy(
                    np.ascontiguousarray(x[start:start + 8])
                )
                probability = torch.sigmoid(model(batch))[:, 0].numpy()
                if not np.isfinite(probability).all():
                    raise RuntimeError("Nonfinite model output")
                prediction[start:start + len(probability)] = probability >= 0.5

        raw = metrics(prediction, reference)
        clipped = metrics(prediction & lung, reference)
        predicted_count = int(prediction.sum())
        outside_count = int(np.count_nonzero(prediction & ~lung))

        row = {
            "method": method,
            "seed": seed,
            "case": case,
            "checkpoint_sha256": digest,
            "predicted_voxels": predicted_count,
            "outside_lung_voxels": outside_count,
            "outside_lung_percent": (
                100 * outside_count / predicted_count
                if predicted_count else None
            ),
            "reference_voxels_outside_lung": int(
                np.count_nonzero(reference & ~lung)
            ),
            **{f"raw_{k}": v for k, v in raw.items()},
            **{f"clipped_{k}": v for k, v in clipped.items()},
        }
        rows.append(row)
        print(
            f"{method} | seed {seed} | {case} | "
            f"raw Dice={raw['dice']:.4f} | "
            f"clipped Dice={clipped['dice']:.4f} | "
            f"outside={outside_count}",
            flush=True,
        )

with (OUT / "per_case_metrics.csv").open(
    "w", newline="", encoding="utf-8"
) as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)

summary = []
print("\nSUMMARY: equally weighted case means, then seed means")
for method in METHODS:
    entry = {"method": method}
    for field in ("raw_dice", "clipped_dice", "outside_lung_percent"):
        seed_means = []
        for seed in (42, 43, 44):
            values = [
                r[field] for r in rows
                if r["method"] == method and r["seed"] == seed
                and r[field] is not None
            ]
            seed_means.append(float(np.mean(values)) if values else None)

        valid = [v for v in seed_means if v is not None]
        entry[field + "_mean"] = float(np.mean(valid)) if valid else None
        entry[field + "_seed_sd"] = (
            float(np.std(valid, ddof=1)) if len(valid) > 1 else None
        )
    summary.append(entry)
    print(json.dumps(entry), flush=True)

(OUT / "summary.json").write_text(
    json.dumps(summary, indent=2), encoding="utf-8"
)
(OUT / "protocol.json").write_text(json.dumps({
    "scope": "Exploratory validation-only containment analysis",
    "cases": list(CASES),
    "seeds": [42, 43, 44],
    "threshold": 0.5,
    "retraining": False,
    "heldout_cases_accessed": False,
    "clipping": "prediction AND supplied reference lung mask",
    "outside_percent_denominator": "all predicted foreground voxels",
    "limitations": [
        "Supplied lung masks are not automatic predictions",
        "Outside supplied lung does not independently establish clinical error",
        "Clipped scores are exploratory and do not replace frozen results",
        "Two validation cases; seed SD is not patient uncertainty",
        "COVID supporting experiment, not traumatic hemorrhage validation"
    ]
}, indent=2), encoding="utf-8")

print("\nSaved:", OUT)
