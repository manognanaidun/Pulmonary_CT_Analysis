from pathlib import Path
import shutil
import hashlib
import csv
import json

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "Final_Deliverables"
RESULTS = ROOT / "Results"

for name in [
    "Figures", "Tables", "Protocols",
    "Code", "Checkpoints", "Documentation"
]:
    (OUT / name).mkdir(parents=True, exist_ok=True)

def copy(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)
    if hashlib.sha256(source.read_bytes()).digest() != \
       hashlib.sha256(destination.read_bytes()).digest():
        raise RuntimeError(f"Copy verification failed: {source}")

# Consolidate figures, tables and experimental protocols.
for source in sorted(RESULTS.rglob("*")):
    if not source.is_file():
        continue

    relative = source.relative_to(RESULTS)
    suffix = source.suffix.lower()

    if suffix in (".png", ".pdf", ".svg"):
        category = "Figures"
    elif suffix == ".csv":
        category = "Tables"
    elif suffix == ".json":
        category = "Protocols"
    else:
        continue

    copy(source, OUT / category / relative)

# Preserve research source code.
for source in sorted((ROOT / "Code").glob("*.py")):
    copy(source, OUT / "Code" / source.name)

for source in sorted((ROOT / "Code").glob("requirements*.txt")):
    copy(source, OUT / "Code" / source.name)

# Copy and verify the nine selected infection checkpoints.
manifest = ROOT / "checkpoint_manifest.csv"

with manifest.open(encoding="utf-8-sig", newline="") as f:
    records = list(csv.DictReader(f))

selected = [
    r for r in records
    if r["relative_path"].replace("\\", "/").endswith("/best_model.pt")
]

assert len(selected) == 9, "Expected nine infection checkpoints"

for row in selected:
    relative = Path(row["relative_path"].replace("\\", "/"))
    source = ROOT / relative

    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    assert digest.lower() == row["sha256"].lower()

    destination = OUT / "Checkpoints" / relative
    copy(source, destination)

    for name in ("config.json", "history.csv"):
        metadata = source.parent / name
        if metadata.exists():
            copy(metadata, destination.parent / name)

copy(manifest, OUT / "Checkpoints/checkpoint_manifest.csv")

# Preserve automatic lung checkpoint.
lung_run = ROOT / (
    "Experiments/automatic_lung_seed42_20261122_134735_904254"
)

lung_checkpoint = lung_run / "best_model.pt"

expected_hash = (
    "4b2aaf436db7437a82bafde428c7eee46"
    "d1cd7bebfa7875d942ac5faa1697a6f"
)

assert hashlib.sha256(
    lung_checkpoint.read_bytes()
).hexdigest() == expected_hash

for source in sorted(lung_run.iterdir()):
    if source.is_file() and (
        source.name == "best_model.pt"
        or source.suffix.lower() in (".csv", ".json")
    ):
        copy(
            source,
            OUT / "Checkpoints/Experiments" /
            lung_run.name / source.name
        )

# Record the scope and limitations.
scope = {
    "study": "Anatomically guided pulmonary CT infection segmentation",
    "dataset": "CoronaCases",
    "methods": [
        "CT-only baseline",
        "CT + lung mask",
        "CT + lung mask + distance transform"
    ],
    "infection_seeds": [42, 43, 44],
    "validation_cases": ["007", "008"],
    "heldout_cases": ["009", "010"],
    "automatic_lung_seed": 42,
    "limitations": [
        "COVID infection proof-of-concept, not trauma validation",
        "Small evaluation cohort",
        "Patient independence not independently verified",
        "Anatomical models require supplied lung masks",
        "Automatic pipeline evaluated on development cases only",
        "Physical spatial units remain unverified",
        "Seed variability is not patient-level uncertainty",
        "No claim of clinical readiness"
    ]
}

(OUT / "Documentation/study_scope.json").write_text(
    json.dumps(scope, indent=2),
    encoding="utf-8"
)

# Create SHA256 inventory.
inventory = []

for source in sorted(OUT.rglob("*")):
    if source.is_file() and source.name != "file_inventory.csv":
        inventory.append({
            "file": source.relative_to(OUT).as_posix(),
            "bytes": source.stat().st_size,
            "sha256": hashlib.sha256(
                source.read_bytes()
            ).hexdigest()
        })

with (OUT / "file_inventory.csv").open(
    "w", newline="", encoding="utf-8"
) as f:
    writer = csv.DictWriter(
        f, fieldnames=["file", "bytes", "sha256"]
    )
    writer.writeheader()
    writer.writerows(inventory)

print("\nFINAL RESEARCH CONSOLIDATION COMPLETE\n")

for folder in sorted(OUT.iterdir()):
    if folder.is_dir():
        files = [f for f in folder.rglob("*") if f.is_file()]
        print(f"{folder.name}: {len(files)} files")

print("\nTotal inventoried files:", len(inventory))
print("Selected infection checkpoints: 9")
print("Automatic lung checkpoints: 1")
print("Total selected checkpoints: 10")
print("Output:", OUT)
print("Original experimental results unchanged.")

