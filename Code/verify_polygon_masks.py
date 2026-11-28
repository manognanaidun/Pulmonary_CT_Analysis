import csv
import json
import hashlib
from pathlib import Path
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.path import Path as PolygonPath
import numpy as np
import pydicom

ROOT = Path(__file__).resolve().parents[1]
PATIENT = "MIDRC-RICORD-1A-419639-000082"
GROUP = "Team 1"
ANNOTATIONS = (
    ROOT / "01_Raw_Data/RICORD_1A"
    / "MIDRC-RICORD-1a_annotations_labelgroup_all_2020-Dec-8.json"
)

with (Path.home() / "Downloads/metadata/metadata.csv").open(
    encoding="utf-8-sig", newline=""
) as f:
    rows = list(csv.DictReader(f))

candidates = [
    r for r in rows
    if r["PatientID"] == PATIENT
    and r["SeriesDescription"] == "ROUTINE CHEST NON-CON"
    and r["completion_status"].lower() == "success"
]
if len(candidates) != 1:
    raise RuntimeError("Expected exactly one matching completed series.")
row = candidates[0]

with ANNOTATIONS.open(encoding="utf-8-sig") as f:
    project = json.load(f)

label_ids = {
    label["id"]
    for group in project["labelGroups"]
    if group["name"] == GROUP
    for label in group["labels"]
    if label["name"] == "Infectious opacity"
    and label["type"] == "LOCAL"
}

by_uid = defaultdict(list)
for dataset in project["datasets"]:
    for a in dataset["annotations"]:
        if (
            a.get("SeriesInstanceUID") == row["SeriesInstanceUID"]
            and a.get("labelId") in label_ids
        ):
            by_uid[a["SOPInstanceUID"]].append(a)

images = {}
for path in Path(row["S5cmdManifestPath"]).rglob("*"):
    if not path.is_file():
        continue
    try:
        ds = pydicom.dcmread(path, stop_before_pixels=True)
    except pydicom.errors.InvalidDicomError:
        continue
    if str(getattr(ds, "SeriesInstanceUID", "")) != row["SeriesInstanceUID"]:
        continue
    uid = str(ds.SOPInstanceUID)
    if uid in images:
        raise RuntimeError("Duplicate image UID.")
    images[uid] = (path, ds)

missing = set(by_uid) - set(images)
if missing:
    raise RuntimeError(f"{len(missing)} annotated images missing locally.")
if not by_uid:
    raise RuntimeError("No target polygons found.")

orientation = np.asarray(
    next(iter(images.values()))[1].ImageOrientationPatient, dtype=float
)
normal = np.cross(orientation[:3], orientation[3:])
normal /= np.linalg.norm(normal)

def position(uid):
    ds = images[uid][1]
    if not np.allclose(
        ds.ImageOrientationPatient, orientation, atol=1e-5, rtol=0
    ):
        raise RuntimeError("Inconsistent orientation.")
    return float(np.dot(ds.ImagePositionPatient, normal))

uids = sorted(by_uid, key=position)
first = images[uids[0]][1]
height, width = int(first.Rows), int(first.Columns)
yy, xx = np.mgrid[:height, :width]
points = np.column_stack((xx.ravel(), yy.ravel()))

masks = []
polygon_count = 0
for uid in uids:
    ds = images[uid][1]
    if (int(ds.Rows), int(ds.Columns)) != (height, width):
        raise RuntimeError("Image dimensions vary.")

    mask = np.zeros((height, width), dtype=bool)
    for a in by_uid[uid]:
        if (a["height"], a["width"]) != (height, width):
            raise RuntimeError("Annotation dimensions mismatch.")

        vertices = np.asarray(
            (a.get("data") or {}).get("vertices", []), dtype=float
        )
        if (
            vertices.ndim != 2 or vertices.shape[1] != 2
            or len(vertices) < 3 or not np.isfinite(vertices).all()
        ):
            raise RuntimeError("Invalid polygon.")

        if (
            vertices[:, 0].min() < 0
            or vertices[:, 0].max() > width - 1
            or vertices[:, 1].min() < 0
            or vertices[:, 1].max() > height - 1
        ):
            raise RuntimeError("Polygon coordinates outside image.")

        # Integer image coordinates are treated as pixel centres.
        # Repeat the first vertex explicitly to close the polygon.
        polygon = PolygonPath(np.vstack([vertices, vertices[0]]))
        filled = polygon.contains_points(points).reshape(height, width)
        if not filled.any():
            raise RuntimeError("Polygon produced an empty mask.")
        mask |= filled
        polygon_count += 1
    masks.append(mask)

masks = np.asarray(masks, dtype=np.uint8)

out = ROOT / "Processed_Data" / "RICORD_QC" / PATIENT
figures = ROOT / "Results" / "QC"
out.mkdir(parents=True, exist_ok=True)
figures.mkdir(parents=True, exist_ok=True)

np.savez_compressed(
    out / "team1_infectious_opacity_annotated_slices.npz",
    masks=masks,
    sop_instance_uids=np.asarray(uids),
    positions_mm=np.asarray([position(uid) for uid in uids]),
    pixel_spacing_mm=np.asarray(first.PixelSpacing, dtype=float)
)

report = {
    "patient_id": PATIENT,
    "series_uid": row["SeriesInstanceUID"],
    "annotation_group": GROUP,
    "target": "Infectious opacity",
    "local_image_count": len(images),
    "annotated_image_count": len(uids),
    "polygon_count": polygon_count,
    "foreground_pixels": int(masks.sum()),
    "annotation_sha256": hashlib.sha256(ANNOTATIONS.read_bytes()).hexdigest(),
    "slice_order": "ascending projection onto image-plane normal",
    "rasterization": "matplotlib Path, integer pixel centres, union per image",
    "coverage": "Only target-annotated slices exported; background completeness unverified.",
    "clinical_scope": "RICORD infectious opacity; not traumatic contusion."
}
(out / "mask_qc_report.json").write_text(
    json.dumps(report, indent=2), encoding="utf-8"
)

indices = [len(uids)//4, len(uids)//2, 3*len(uids)//4]
fig, axes = plt.subplots(3, 3, figsize=(12, 12))

for r, index in enumerate(indices):
    uid = uids[index]
    ds = pydicom.dcmread(images[uid][0])
    if not hasattr(ds, "RescaleSlope") or not hasattr(ds, "RescaleIntercept"):
        raise RuntimeError("Missing CT rescale parameters.")
    hu = ds.pixel_array.astype(np.float32)
    hu = hu * float(ds.RescaleSlope) + float(ds.RescaleIntercept)
    mask = masks[index]

    axes[r, 0].imshow(hu, cmap="gray", vmin=-1000, vmax=400)
    axes[r, 1].imshow(mask, cmap="gray", vmin=0, vmax=1)
    axes[r, 2].imshow(hu, cmap="gray", vmin=-1000, vmax=400)
    axes[r, 2].imshow(
        np.ma.masked_where(mask == 0, mask),
        cmap="spring", vmin=0, vmax=1, alpha=0.4
    )
    for a in by_uid[uid]:
        v = np.asarray(a["data"]["vertices"])
        v = np.vstack([v, v[0]])
        axes[r, 2].plot(v[:, 0], v[:, 1], color="lime", linewidth=0.7)

    instance = getattr(ds, "InstanceNumber", "?")
    for ax, title in zip(
        axes[r], ["CT", "Binary mask", "Mask + original polygon"]
    ):
        ax.set_title(f"{title} | instance {instance}")
        ax.axis("off")

fig.tight_layout()
figure_path = figures / "ricord_000082_team1_mask_verification.png"
fig.savefig(figure_path, dpi=200, bbox_inches="tight")
plt.close(fig)

print(json.dumps(report, indent=2))
print("\nMasks and report:", out)
print("Verification figure:", figure_path)
print("Finished. No figure window is blocking PowerShell.")
