from pathlib import Path
import json
import csv
import hashlib

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "Final_Deliverables"
OUT.mkdir(exist_ok=True)

manifest_path = (
    OUT / "Protocols" /
    "frozen_3d_evaluation_manifest.json"
)

manifest = json.loads(
    manifest_path.read_text(encoding="utf-8-sig")
)

def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)
    return h.hexdigest()

assert len(manifest["models"]) == 17

for model in manifest["models"]:
    checkpoint = ROOT / model["checkpoint"]
    assert checkpoint.exists()
    assert sha256(checkpoint) == model["checkpoint_sha256"]

print("All 17 frozen 3D checkpoints verified.")

def latest_completed(prefix, required):
    candidates = sorted(
        (ROOT / "Results").glob(prefix + "*")
    )
    candidates = [
        p for p in candidates
        if all((p / name).is_file() for name in required)
    ]
    assert candidates, prefix
    return candidates[-1]

reserved = latest_completed(
    "final_3d_reserved_evaluation_",
    ["summary.json", "aggregate_metrics.csv",
     "per_case_metrics.csv"]
)

spatial = latest_completed(
    "spatial_quantification_",
    ["protocol.json", "lesion_quantification.csv",
     "regional_quantification.csv", "slice_burden.csv"]
)

anatomical = latest_completed(
    "final_anatomical_quantification_",
    ["protocol.json", "source_grid_metrics.csv",
     "anatomical_regional_metrics.csv"]
)

efficiency = latest_completed(
    "label_efficiency_seed42_",
    ["summary.json", "label_efficiency.csv"]
)

def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

assert len(read_csv(
    reserved / "per_case_metrics.csv"
)) == 34

assert len(read_csv(
    reserved / "aggregate_metrics.csv"
)) == 17

assert len(read_csv(
    efficiency / "label_efficiency.csv"
)) == 16

assert len(read_csv(
    anatomical / "source_grid_metrics.csv"
)) == 10

assert len(read_csv(
    anatomical / "anatomical_regional_metrics.csv"
)) == 60

exports = list(
    (anatomical / "NIfTI").glob("*.nii.gz")
)

assert len(exports) == 10

inventory = {
    "frozen_3d_models": 17,
    "reserved_model_case_evaluations": 34,
    "label_efficiency_configurations": 16,
    "source_grid_evaluations": 10,
    "anatomical_regional_measurements": 60,
    "nifti_exports": 10,
    "sources": {
        "reserved_evaluation":
            reserved.relative_to(ROOT).as_posix(),
        "spatial_quantification":
            spatial.relative_to(ROOT).as_posix(),
        "anatomical_quantification":
            anatomical.relative_to(ROOT).as_posix(),
        "label_efficiency":
            efficiency.relative_to(ROOT).as_posix()
    },
    "limitations": [
        "COVID proof-of-concept, not trauma validation",
        "Unknown source spatial units",
        "No verified physical volume in mL",
        "Geometric laterality proxies",
        "Single-seed 3D experiments",
        "Small evaluation cohort",
        "MiM-inspired adaptation",
        "Supplied lung masks for anatomical models"
    ]
}

output = OUT / "final_3d_research_inventory.json"

output.write_text(
    json.dumps(inventory, indent=2),
    encoding="utf-8"
)

print(json.dumps(inventory, indent=2))

print("\nFINAL 3D RESEARCH AUDIT COMPLETE")
print("Saved:", output)

