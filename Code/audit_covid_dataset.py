import csv
import json
from pathlib import Path

import nibabel as nib
import numpy as np

root = Path(__file__).resolve().parents[1]
data = root / "archive"
out = root / "Documentation"
out.mkdir(exist_ok=True)

with (data / "metadata.csv").open(
    encoding="utf-8-sig", newline=""
) as f:
    rows = list(csv.DictReader(f))

index = {}
for p in data.rglob("*"):
    if p.is_file() and p.name.endswith((".nii", ".nii.gz")):
        index.setdefault((p.parent.name, p.name), []).append(p)

def resolve(value):
    parts = value.replace("\\", "/").split("/")
    matches = index.get(tuple(parts[-2:]), [])
    if len(matches) != 1:
        raise RuntimeError(f"Expected one file for {value}; found {len(matches)}")
    return matches[0]

results = []
for number, row in enumerate(rows, 1):
    record = {"row": number}
    try:
        paths = {
            key: resolve(row[key])
            for key in ("ct_scan", "lung_mask", "infection_mask")
        }
        record.update({key: str(value) for key, value in paths.items()})
        images = {key: nib.load(path) for key, path in paths.items()}
        ct = images["ct_scan"]

        if len(ct.shape) != 3:
            raise RuntimeError("CT is not 3D.")
        for key, image in images.items():
            if image.shape != ct.shape:
                raise RuntimeError(f"{key}: shape mismatch")
            if not np.allclose(image.affine, ct.affine, atol=1e-4, rtol=0):
                raise RuntimeError(f"{key}: affine mismatch")

        matrix = ct.affine[:3, :3]
        spacing = np.linalg.norm(matrix, axis=0)
        if np.any(spacing <= 0):
            raise RuntimeError("Invalid spacing.")
        directions = matrix / spacing
        if not np.allclose(directions.T @ directions, np.eye(3), atol=1e-4):
            raise RuntimeError("Sheared image grid.")

        lung_values = np.asarray(images["lung_mask"].dataobj)
        infection_values = np.asarray(images["infection_mask"].dataobj)
        if not np.isfinite(lung_values).all():
            raise RuntimeError("Non-finite lung labels.")
        if not np.isfinite(infection_values).all():
            raise RuntimeError("Non-finite infection labels.")
        if not set(np.unique(lung_values)).issubset({0, 1, 2}):
            raise RuntimeError("Unexpected lung labels.")
        if not set(np.unique(infection_values)).issubset({0, 1}):
            raise RuntimeError("Unexpected infection labels.")

        lung = lung_values > 0
        infection = infection_values > 0
        if not lung.any():
            raise RuntimeError("Empty lung mask.")

        values = ct.get_fdata(dtype=np.float32)
        if not np.isfinite(values).all():
            raise RuntimeError("Non-finite CT intensities.")

        outside = int(np.count_nonzero(infection & ~lung))
        infection_count = int(infection.sum())
        record.update({
            "case_id": paths["ct_scan"].name,
            "shape": str(ct.shape),
            "orientation": "".join(nib.aff2axcodes(ct.affine)),
            "spacing": str(tuple(float(v) for v in spacing)),
            "spatial_unit": ct.header.get_xyzt_units()[0],
            "ct_min": float(values.min()),
            "ct_max": float(values.max()),
            "lung_voxels": int(lung.sum()),
            "infection_voxels": infection_count,
            "infection_outside_lung_percent":
                100 * outside / max(infection_count, 1),
            "lung_touches_edge": bool(any(
                np.take(lung, edge, axis=axis).any()
                for axis in range(3) for edge in (0, -1)
            )),
            "status": "STRUCTURAL_PASS"
        })
        print(
            f"[{number}/{len(rows)}] {record['case_id']} | "
            f"range {record['ct_min']:.1f} to {record['ct_max']:.1f} | "
            f"outside lung {record['infection_outside_lung_percent']:.2f}%",
            flush=True
        )
        del values, lung_values, infection_values, lung, infection
    except Exception as error:
        record["status"] = "REVIEW_REQUIRED"
        record["error"] = str(error)
        print(f"[{number}/{len(rows)}] REVIEW: {error}", flush=True)
    results.append(record)

fields = list(dict.fromkeys(key for record in results for key in record))
report = out / "covid_dataset_audit.csv"
with report.open("w", encoding="utf-8", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(results)

summary = {
    "metadata_rows": len(rows),
    "structural_passes": sum(
        r["status"] == "STRUCTURAL_PASS" for r in results
    ),
    "review_required": sum(
        r["status"] == "REVIEW_REQUIRED" for r in results
    ),
    "unique_resolved_ct_paths": len({
        r["ct_scan"] for r in results if "ct_scan" in r
    }),
    "note": (
        "Structural checks do not establish patient independence, "
        "intensity units, contrast status, or annotation accuracy. "
        "No training/test split created."
    )
}
(out / "covid_dataset_audit_summary.json").write_text(
    json.dumps(summary, indent=2), encoding="utf-8"
)
print("\nSUMMARY")
print(json.dumps(summary, indent=2))
print("Saved audit:", report)
