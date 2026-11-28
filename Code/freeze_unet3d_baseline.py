from pathlib import Path
import json
import hashlib

root = Path(__file__).resolve().parents[1]

run = root / "Experiments" / (
    "unet3d_baseline_seed42_20261126_193943_513807"
)

evaluation = root / "Results" / (
    "unet3d_threshold_overlap_20261126_203619_661345"
)

checkpoint = run / "best_model.pt"

summary = json.loads(
    (evaluation / "summary.json").read_text(
        encoding="utf-8-sig"
    )
)

selected = summary["best_validation_configuration"]

assert selected["method"] == "overlap_gaussian"
assert summary["checkpoint_epoch"] == 4
assert summary["reserved_cases_accessed"] is False

protocol = {
    "experiment": "E1",
    "architecture": "Compact 3D U-Net",
    "input_channels": 1,
    "base_channels": 8,
    "seed": 42,
    "checkpoint": checkpoint.relative_to(root).as_posix(),
    "checkpoint_sha256": hashlib.sha256(
        checkpoint.read_bytes()
    ).hexdigest(),
    "checkpoint_epoch": 4,
    "patch_size": [32, 64, 64],
    "stride": [16, 32, 32],
    "overlap_fraction": 0.5,
    "reconstruction": "Gaussian-weighted probability averaging",
    "gaussian_sigma_normalized": 0.4,
    "minimum_gaussian_weight": 0.001,
    "threshold": selected["threshold"],
    "validation_metrics": selected,
    "validation_cases": summary["cases"],
    "reserved_cases_accessed": False,
    "scope": "COVID supporting experiment",
    "status": "Frozen development baseline",
    "limitations": [
        "One training seed",
        "Two validation cases",
        "Inference parameters selected on validation data",
        "Not an independent performance estimate",
        "Not traumatic hemorrhage validation"
    ]
}

output = run / "frozen_inference_protocol.json"

with output.open("x", encoding="utf-8") as f:
    json.dump(protocol, f, indent=2)

print(json.dumps(protocol, indent=2))
print("\nE1 BASELINE PROTOCOL FROZEN")
print("Saved:", output)

