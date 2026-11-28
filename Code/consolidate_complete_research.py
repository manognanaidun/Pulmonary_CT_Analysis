from pathlib import Path
from datetime import datetime
import shutil
import hashlib
import csv
import json

ROOT = Path(__file__).resolve().parents[1]
FINAL = ROOT / "Final_Deliverables"

OLD = FINAL / "Research_Package_20261126_221558"

OUT = FINAL / (
    "Complete_Research_Package_" +
    datetime.now().strftime("%Y%m%d_%H%M%S")
)

assert OLD.is_dir()
assert not OUT.exists()

shutil.copytree(OLD, OUT)

sources = {
    "Surface_Accuracy":
        "surface_distance_evaluation_20261126_222336_717074",

    "Volumetric_Visualization":
        "volumetric_visualization_20261126_223841_392719",

    "Final_Quantitative_Analysis":
        "final_quantitative_analysis_20261126_224004_819496"
}

def sha256(path):
    h = hashlib.sha256()

    with path.open("rb") as f:
        for block in iter(
            lambda: f.read(1048576), b""
        ):
            h.update(block)

    return h.hexdigest()

def copy_verified(source, destination):

    destination.parent.mkdir(
        parents=True, exist_ok=True
    )

    shutil.copy2(source, destination)

    assert sha256(source) == sha256(destination)

for category, folder in sources.items():

    source = ROOT / "Results" / folder

    assert source.is_dir()

    for file in source.rglob("*"):

        if not file.is_file():
            continue

        if file.suffix.lower() in (
            ".png", ".pdf", ".svg"
        ):
            destination = "Figures"

        elif file.suffix.lower() == ".csv":
            destination = "Tables"

        elif file.suffix.lower() == ".json":
            destination = "Protocols"

        else:
            continue

        copy_verified(
            file,
            OUT / destination / category /
            file.relative_to(source)
        )

# Update all Python source files.
for file in (ROOT / "Code").glob("*.py"):

    copy_verified(
        file,
        OUT / "Code" / file.name
    )

# Promote the final master results table.
copy_verified(
    ROOT / "Results" /
    sources["Final_Quantitative_Analysis"] /
    "MASTER_FINAL_3D_RESULTS.csv",

    OUT / "Tables" /
    "MASTER_FINAL_3D_RESULTS.csv"
)

# Record the current software environment.
import subprocess
import sys

environment = subprocess.check_output(
    [sys.executable, "-m", "pip", "freeze"],
    text=True
)

(OUT / "Documentation" /
 "environment_snapshot.txt").write_text(
    environment, encoding="utf-8"
)

# Preserve updated study scope.
status = {
    "computational_study":
        "Completed COVID proof-of-concept experiments",

    "frozen_3d_models": 17,
    "reserved_model_case_evaluations": 34,
    "label_efficiency_configurations": 16,
    "source_grid_evaluations": 10,
    "surface_distance_evaluations": 10,
    "physical_volume_evaluations": 10,
    "anatomical_regional_measurements": 60,
    "nifti_exports": 10,
    "volumetric_visualization_panels": 6,

    "additional_results": sources,

    "limitations": [
        "COVID infection rather than traumatic hemorrhage",
        "No pathology differentiation validation",
        "No independent external cohort",
        "Single-seed 3D experiments",
        "Two reserved evaluation cases",
        "Supplied lung masks for anatomical models",
        "MiM-inspired implementation",
        "Physical volumes conditional on mask metadata",
        "Surface distances in affine header units",
        "Geometric laterality proxies",
        "Display-only mesh subsampling"
    ],

    "public_redistribution_reviewed": False,
    "standalone_reproducibility_verified": False
}

(OUT / "Protocols" /
 "FINAL_STUDY_STATUS.json").write_text(
    json.dumps(status, indent=2),
    encoding="utf-8"
)

# Rebuild file inventory.
inventory_path = OUT / "file_inventory.csv"

records = []

for file in sorted(OUT.rglob("*")):

    if not file.is_file():
        continue

    if file == inventory_path:
        continue

    records.append({
        "file": file.relative_to(OUT).as_posix(),
        "bytes": file.stat().st_size,
        "sha256": sha256(file)
    })

with inventory_path.open(
    "w", newline="", encoding="utf-8"
) as f:

    writer = csv.DictWriter(
        f, fieldnames=list(records[0])
    )

    writer.writeheader()
    writer.writerows(records)

print("\nCOMPLETE RESEARCH PACKAGE CREATED\n")

for folder in sorted(OUT.iterdir()):

    if folder.is_dir():

        count = sum(
            f.is_file()
            for f in folder.rglob("*")
        )

        print(folder.name, ":", count, "files")

print("\nTotal inventoried files:", len(records))

print(
    "Package size (MB):",
    round(
        sum(r["bytes"] for r in records)
        / 1048576, 2
    )
)

print("Saved:", OUT)
print("Previous research archive unchanged.")

