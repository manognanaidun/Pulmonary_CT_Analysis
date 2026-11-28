import csv
import gc
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from torch.nn.functional import interpolate
from scipy.ndimage import distance_transform_edt

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "archive"
OUT = ROOT / "Processed_Data" / "CoronaCases128"
OUT.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(4)

def resize_slices(volume, nearest=False):
    # NIfTI axes (i,j,k) -> slices (k,j,i).
    tensor = torch.from_numpy(
        np.ascontiguousarray(volume.transpose(2, 1, 0), dtype=np.float32)
    )[:, None]
    options = {} if nearest else {"align_corners": False}
    result = interpolate(
        tensor, size=(128, 128),
        mode="nearest" if nearest else "bilinear", **options
    )
    return result[:, 0].numpy()

records = []
for number in range(1, 11):
    case = f"coronacases_{number:03d}"
    print(f"[{number}/10] Processing {case}...", flush=True)

    ct_path = DATA / "ct_scans" / f"coronacases_org_{number:03d}.nii"
    lung_path = DATA / "lung_mask" / f"{case}.nii"
    target_path = DATA / "infection_mask" / f"{case}.nii"
    images = [nib.load(p) for p in (ct_path, lung_path, target_path)]
    ct_img, lung_img, target_img = images

    for image in images:
        if image.shape != ct_img.shape or not np.allclose(
            image.affine, ct_img.affine, atol=1e-4, rtol=0
        ):
            raise RuntimeError(f"{case}: grid mismatch.")

    matrix = ct_img.affine[:3, :3]
    spacing = np.linalg.norm(matrix, axis=0)
    if np.any(spacing <= 0) or not np.allclose(
        (matrix / spacing).T @ (matrix / spacing),
        np.eye(3), atol=1e-4
    ):
        raise RuntimeError(f"{case}: invalid or sheared grid.")

    ct = ct_img.get_fdata(dtype=np.float32)
    lung = np.asarray(lung_img.dataobj) > 0
    target = np.asarray(target_img.dataobj) > 0
    if not np.isfinite(ct).all() or not lung.any():
        raise RuntimeError(f"{case}: invalid CT or empty lung.")

    # Fixed, provisional numeric window for this HU-like subset.
    # Does not assert that source intensity units have been verified.
    ct = (np.clip(ct, -1000, 400) + 1000) / 1400
    ct128 = resize_slices(ct)
    lung128 = (resize_slices(lung, nearest=True) > 0.5).astype(np.uint8)
    target128 = (resize_slices(target, nearest=True) > 0.5).astype(np.uint8)
    del ct

    # Reference lung mask only; infection labels do not construct distance.
    padded = np.pad(lung, 1, constant_values=False)
    distance64 = distance_transform_edt(padded, sampling=spacing)
    distance = distance64[1:-1, 1:-1, 1:-1].astype(np.float32)
    del distance64, padded
    maximum = float(distance.max())
    if maximum <= 0:
        raise RuntimeError(f"{case}: invalid distance.")

    # Dimensionless per-volume normalization avoids claiming mm.
    distance /= maximum
    distance128 = resize_slices(distance)
    del distance

    output_path = OUT / f"{case}.npz"
    np.savez_compressed(
        output_path,
        ct=ct128.astype(np.float32),
        lung=lung128,
        target=target128,
        distance=distance128.astype(np.float32),
        source_slice_indices=np.arange(ct128.shape[0]),
        original_shape=np.asarray(ct_img.shape),
        original_affine=ct_img.affine
    )

    record = {
        "case_id": case,
        "processed_file": str(output_path),
        "slices": int(ct128.shape[0]),
        "slices_with_infection": int(
            (target128.sum(axis=(1, 2)) > 0).sum()
        ),
        "source_infection_voxels": int(target.sum()),
        "source_infection_outside_lung_voxels":
            int(np.count_nonzero(target & ~lung)),
        "spatial_unit": ct_img.header.get_xyzt_units()[0],
        "raw_distance_max_header_units": maximum
    }
    records.append(record)
    print(
        f"  Saved {record['slices']} slices; "
        f"{record['slices_with_infection']} contain resized infection labels.",
        flush=True
    )
    del ct128, lung128, target128, distance128, lung, target, images
    gc.collect()

with (OUT / "manifest.csv").open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=list(records[0]))
    writer.writeheader()
    writer.writerows(records)

protocol = {
    "scope": "COVID technical experiments; not contusion validation",
    "cases": len(records),
    "output_axes": "slice, row, column",
    "image_size": [128, 128],
    "ct_processing": "Provisional fixed numeric clipping [-1000,400], scaled to [0,1]",
    "distance": "3D foreground-to-background EDT, divided by each volume maximum",
    "distance_units": "dimensionless after normalization",
    "lung_source": "supplied reference lung segmentation",
    "resizing": "bilinear CT/distance; nearest-neighbour binary masks",
    "coverage": "All source slices retained; no lesion-based slice selection",
    "splits": "Not assigned; patient identity and source grouping still to establish",
    "limitations": [
        "Source intensity units and acquisition require verification",
        "Reference lung masks do not demonstrate automatic lung segmentation",
        "Resizing may remove small lesions; evaluate source-grid metrics later",
        "No physical volume measurements from resized arrays alone"
    ]
}
(OUT / "preprocessing_protocol.json").write_text(
    json.dumps(protocol, indent=2), encoding="utf-8"
)

print("\nPREPROCESSING FINISHED")
print("Cases:", len(records))
print("Total slices:", sum(r["slices"] for r in records))
print("Saved to:", OUT)
