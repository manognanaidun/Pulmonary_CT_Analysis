from pathlib import Path
import json
import csv
import hashlib

ROOT = Path(__file__).resolve().parents[1]

SOURCE = ROOT / "Results" / (
    "label_efficiency_seed42_20261126_213155_761958"
)

OUT = ROOT / "Final_Deliverables" / "Protocols"
OUT.mkdir(parents=True, exist_ok=True)

def read_json(path):
    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )

def sha256(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()

split = read_json(
    ROOT / "Experiments" /
    "coronacases_development_split.json"
)

with (SOURCE / "label_efficiency.csv").open(
    encoding="utf-8-sig", newline=""
) as f:
    rows = list(csv.DictReader(f))

assert len(rows) == 16

expected = {
    (method, n)
    for method in (
        "supervised", "ssl", "anatomy", "proposed"
    )
    for n in (1, 2, 3, 6)
}

assert {
    (r["method"], int(r["labeled_cases"]))
    for r in rows
} == expected

models = []

for row in rows:

    run = ROOT / row["experiment_path"]
    evaluation = ROOT / row["evaluation_path"]

    checkpoint = run / "best_model.pt"

    config = read_json(run / "config.json")
    summary = read_json(evaluation / "summary.json")

    selected = summary[
        "best_validation_configuration"
    ]

    assert summary["reserved_cases_accessed"] is False
    assert set(config["train"]).isdisjoint(
        split["reserved"]
    )
    assert set(summary["cases"]) == set(
        split["validation"]
    )

    assert abs(
        float(row["optimized_dice"])
        - selected["mean_dice"]
    ) < 1e-8

    assert abs(
        float(row["threshold"])
        - selected["threshold"]
    ) < 1e-8

    assert selected["method"] == "overlap_gaussian"

    method = row["method"]

    models.append({
        "method": method,
        "architecture": "CompactSwin3D",
        "embedding_dimension": 16,
        "input_channels":
            3 if method in (
                "anatomy", "proposed"
            ) else 1,
        "labeled_cases": int(row["labeled_cases"]),
        "training_cases": config["train"],
        "checkpoint":
            checkpoint.relative_to(ROOT).as_posix(),
        "checkpoint_sha256": sha256(checkpoint),
        "checkpoint_epoch":
            summary["checkpoint_epoch"],
        "threshold": selected["threshold"],
        "validation_dice": selected["mean_dice"],
        "evaluation_source":
            evaluation.relative_to(ROOT).as_posix()
    })

# Add frozen 3D U-Net baseline.
unet_run = ROOT / "Experiments" / (
    "unet3d_baseline_seed42_20261126_193943_513807"
)

unet = read_json(
    unet_run / "frozen_inference_protocol.json"
)

assert sha256(
    ROOT / unet["checkpoint"]
) == unet["checkpoint_sha256"]

models.append({
    "method": "unet",
    "architecture": "CompactUNet3D",
    "base_channels": 8,
    "input_channels": 1,
    "labeled_cases": 6,
    "training_cases": split["train"],
    "checkpoint": unet["checkpoint"],
    "checkpoint_sha256":
        unet["checkpoint_sha256"],
    "checkpoint_epoch":
        unet["checkpoint_epoch"],
    "threshold": unet["threshold"],
    "validation_dice":
        unet["validation_metrics"]["mean_dice"]
})

manifest = {
    "scope": "COVID supporting experiment",
    "status": "Frozen before 3D reserved-case evaluation",
    "seed": 42,
    "patch_size": [32,64,64],
    "stride": [16,32,32],
    "reconstruction":
        "Gaussian-weighted probability averaging",
    "gaussian_sigma_normalized": 0.4,
    "minimum_gaussian_weight": 0.001,
    "postprocessing": "None",
    "validation_cases": split["validation"],
    "reserved_cases": split["reserved"],
    "models": models,
    "limitations": [
        "Single model seed",
        "Single nested label subset sequence",
        "Two reserved cases",
        "Reserved cases previously evaluated in 2D study",
        "Supplied lung masks required by anatomical models",
        "Patient independence not independently verified",
        "Not trauma-specific validation"
    ]
}

output = OUT / "frozen_3d_evaluation_manifest.json"

with output.open("x", encoding="utf-8") as f:
    json.dump(manifest, f, indent=2)

print("\nFROZEN 3D EVALUATION MANIFEST COMPLETE")
print("Models:", len(models))
print("Swin configurations:", len(rows))
print("U-Net configurations: 1")
print("Reserved cases:", split["reserved"])
print("Saved:", output)

for model in sorted(
    models,
    key=lambda m: (
        m["labeled_cases"], m["method"]
    )
):
    print(
        model["method"],
        model["labeled_cases"],
        "threshold:", model["threshold"],
        "validation Dice:",
        round(model["validation_dice"], 4)
    )

