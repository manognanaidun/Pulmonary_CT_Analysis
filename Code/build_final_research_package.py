from pathlib import Path
from datetime import datetime
import shutil
import hashlib
import json
import csv
import statistics

ROOT = Path(__file__).resolve().parents[1]
FINAL = ROOT / "Final_Deliverables"

OUT = FINAL / (
    "Research_Package_" +
    datetime.now().strftime("%Y%m%d_%H%M%S")
)

OUT.mkdir(parents=True, exist_ok=False)

for name in (
    "Figures", "Tables", "Protocols",
    "Code", "Checkpoints", "Predictions",
    "Documentation"
):
    (OUT / name).mkdir()

def read_json(path):
    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )

def read_csv(path):
    with path.open(
        encoding="utf-8-sig", newline=""
    ) as f:
        return list(csv.DictReader(f))

def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(
            lambda: f.read(1048576), b""
        ):
            h.update(block)
    return h.hexdigest()

def copy(source, destination):
    destination.parent.mkdir(
        parents=True, exist_ok=True
    )
    shutil.copy2(source, destination)
    assert sha256(source) == sha256(destination)

audit = read_json(
    FINAL / "final_3d_research_inventory.json"
)

manifest = read_json(
    FINAL / "Protocols" /
    "frozen_3d_evaluation_manifest.json"
)

# Preserve earlier 2D research archive.
for category in (
    "Figures", "Tables", "Protocols",
    "Checkpoints", "Documentation"
):
    source = FINAL / category

    if source.exists():
        for file in source.rglob("*"):
            if file.is_file():
                copy(
                    file,
                    OUT / category / "Previous_Archive" /
                    file.relative_to(source)
                )

# Preserve all current Python implementations.
for file in (ROOT / "Code").glob("*.py"):
    copy(file, OUT / "Code" / file.name)

# Consolidate completed experimental outputs.
for category, relative in audit["sources"].items():

    source = ROOT / relative

    for file in source.rglob("*"):

        if not file.is_file():
            continue

        suffix = file.suffix.lower()

        if suffix in (".png", ".pdf", ".svg"):
            destination = "Figures"
        elif suffix == ".csv":
            destination = "Tables"
        elif suffix == ".json":
            destination = "Protocols"
        elif suffix in (".npz", ".nii", ".gz"):
            destination = "Predictions"
        else:
            continue

        copy(
            file,
            OUT / destination / category /
            file.relative_to(source)
        )

# Preserve the 17 frozen 3D checkpoints,
# training histories and validation evaluations.
for model in manifest["models"]:

    checkpoint = ROOT / model["checkpoint"]

    assert sha256(checkpoint) == \
        model["checkpoint_sha256"]

    name = (
        f"{model['method']}_"
        f"{model['labeled_cases']}cases"
    )

    copy(
        checkpoint,
        OUT / "Checkpoints" / "3D" /
        name / "best_model.pt"
    )

    for file in checkpoint.parent.iterdir():

        if file.is_file() and file.suffix in (
            ".json", ".csv"
        ):
            copy(
                file,
                OUT / "Protocols" / "Training" /
                name / file.name
            )

    if "evaluation_source" in model:

        evaluation = ROOT / model["evaluation_source"]

        for file in evaluation.iterdir():

            if not file.is_file():
                continue

            if file.suffix in (".png", ".pdf"):
                category = "Figures"
            elif file.suffix == ".csv":
                category = "Tables"
            elif file.suffix == ".json":
                category = "Protocols"
            else:
                continue

            copy(
                file,
                OUT / category / "Inference_Analysis" /
                name / file.name
            )

# Preserve self-supervised pretraining.
ssl = ROOT / "Experiments" / (
    "swin3d_mim_inspired_pretrain_seed42_"
    "20261126_212108_085803"
)

for file in ssl.iterdir():

    if not file.is_file():
        continue

    if file.suffix == ".pt":
        category = "Checkpoints"
    elif file.suffix in (".png", ".pdf"):
        category = "Figures"
    elif file.suffix == ".csv":
        category = "Tables"
    elif file.suffix == ".json":
        category = "Protocols"
    else:
        continue

    copy(
        file,
        OUT / category / "Self_Supervised" /
        file.name
    )

# Preserve benchmark and U-Net inference results.
for relative in (
    "Results/unet3d_threshold_overlap_20261126_203619_661345",
    "Results/unet3d_baseline_seed42_diagnostics",
    "Results/swin3d_benchmark_20261126_211637_098810"
):
    source = ROOT / relative

    for file in source.iterdir():

        if not file.is_file():
            continue

        if file.suffix in (".png", ".pdf"):
            category = "Figures"
        elif file.suffix == ".csv":
            category = "Tables"
        elif file.suffix == ".json":
            category = "Protocols"
        else:
            continue

        copy(
            file,
            OUT / category / source.name / file.name
        )

# Create comprehensive manuscript results table.
reserved = ROOT / audit["sources"]["reserved_evaluation"]
anatomical = ROOT / audit["sources"]["anatomical_quantification"]

aggregate = read_csv(
    reserved / "aggregate_metrics.csv"
)

source_grid = read_csv(
    anatomical / "source_grid_metrics.csv"
)

master = []

for method in (
    "unet", "supervised", "ssl",
    "anatomy", "proposed"
):

    record = next(
        r for r in aggregate
        if r["method"] == method
        and int(r["labeled_cases"]) == 6
    )

    selected = [
        r for r in source_grid
        if r["method"] == method
    ]

    assert len(selected) == 2

    def mean(key):
        values = [
            float(r[key]) for r in selected
            if r[key] not in ("", None)
        ]
        return statistics.mean(values) if values else None

    master.append({
        "model": method,
        "validation_dice_128":
            float(record["validation_dice"]),
        "reserved_dice_128":
            float(record["mean_dice"]),
        "reserved_dice_source_grid":
            mean("source_grid_dice"),
        "reserved_iou_source_grid":
            mean("source_grid_iou"),
        "outside_lung_percent_source_grid":
            mean("outside_lung_percent"),
        "burden_error_pp_source_grid":
            mean("absolute_burden_error_pp"),
        "frozen_threshold":
            float(record["threshold"])
    })

with (OUT / "Tables" /
      "MASTER_3D_RESULTS.csv").open(
    "w", newline="", encoding="utf-8"
) as f:
    writer = csv.DictWriter(
        f, fieldnames=list(master[0])
    )
    writer.writeheader()
    writer.writerows(master)

# Record scope and restrictions.
documentation = """# Pulmonary CT Research Package

## Study scope

COVID pulmonary infection segmentation and quantification
as a technical proof of concept for anatomically guided
pulmonary lesion analysis.

## Implemented methods

- Compact 2D and 3D U-Net
- Compact 3D shifted-window transformer
- MiM-inspired masked reconstruction pretraining
- Anatomical lung mask and distance-transform guidance
- Gaussian-weighted volumetric reconstruction
- Infection-label efficiency experiments
- Anatomical and self-supervised ablations
- Original-grid segmentation and spatial quantification

## Limitations

- No trauma-specific diagnostic validation.
- No verified physical lesion volume in mL.
- Supplied lung masks required by anatomical models.
- Laterality uses geometric proxies.
- Small evaluation cohort and single-seed 3D experiments.
- Reserved cases previously evaluated in the 2D study.
- MiM-inspired adaptation, not exact reproduction.

## Distribution

This is a private research archive.

Review dataset licensing, CT-derived figures, prediction
files, checkpoint redistribution rights and local paths
before creating a public repository.
"""

(OUT / "Documentation" / "README.md").write_text(
    documentation, encoding="utf-8"
)

copy(
    FINAL / "final_3d_research_inventory.json",
    OUT / "Protocols" / "final_3d_research_inventory.json"
)

# Generate file-level integrity inventory.
inventory = []

for file in sorted(OUT.rglob("*")):

    if file.is_file():

        inventory.append({
            "file": file.relative_to(OUT).as_posix(),
            "bytes": file.stat().st_size,
            "sha256": sha256(file)
        })

with (OUT / "file_inventory.csv").open(
    "w", newline="", encoding="utf-8"
) as f:

    writer = csv.DictWriter(
        f, fieldnames=list(inventory[0])
    )

    writer.writeheader()
    writer.writerows(inventory)

print("\nFINAL RESEARCH PACKAGE COMPLETE\n")

for folder in sorted(OUT.iterdir()):

    if folder.is_dir():
        files = [
            f for f in folder.rglob("*")
            if f.is_file()
        ]
        print(folder.name, ":", len(files), "files")

print("\nTotal inventoried files:", len(inventory))

print(
    "Package size (MB):",
    round(sum(r["bytes"] for r in inventory)/1048576, 2)
)

print("\nMASTER 3D RESULTS")

for row in master:
    print(json.dumps(row))

print("\nSaved:", OUT)
print("Original experimental files unchanged.")

