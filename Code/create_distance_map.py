import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from scipy.ndimage import distance_transform_edt

root = Path(__file__).resolve().parents[1]
data = root / "archive"
case = "coronacases_001"

ct_img = nib.load(data / "ct_scans/coronacases_org_001.nii")
lung_img = nib.load(data / "lung_mask" / f"{case}.nii")
infection_img = nib.load(data / "infection_mask" / f"{case}.nii")

for image in (lung_img, infection_img):
    if image.shape != ct_img.shape:
        raise RuntimeError("Shape mismatch.")
    if not np.allclose(image.affine, ct_img.affine, atol=1e-4, rtol=0):
        raise RuntimeError("Affine mismatch.")

# Check that axis spacings can represent physical Euclidean distances.
matrix = ct_img.affine[:3, :3]
spacing = np.linalg.norm(matrix, axis=0)
if np.any(spacing <= 0):
    raise RuntimeError("Invalid voxel spacing.")
directions = matrix / spacing
if not np.allclose(directions.T @ directions, np.eye(3), atol=1e-4):
    raise RuntimeError("Sheared image grid; resampling required.")

spatial_unit = ct_img.header.get_xyzt_units()[0]
unit_label = "mm" if spatial_unit == "mm" else f"header units ({spatial_unit})"

ct = ct_img.get_fdata(dtype=np.float32)
lung_values = np.asarray(lung_img.dataobj)
infection_values = np.asarray(infection_img.dataobj)

if not all(np.isfinite(a).all() for a in
           (ct, lung_values, infection_values)):
    raise RuntimeError("Non-finite image or mask values.")
if not set(np.unique(lung_values)).issubset({0, 1, 2}):
    raise RuntimeError("Unexpected lung labels.")
if not set(np.unique(infection_values)).issubset({0, 1}):
    raise RuntimeError("Unexpected infection labels.")

lung = lung_values > 0
infection = infection_values > 0
if not lung.any() or not infection.any():
    raise RuntimeError("Empty lung or infection mask.")

touches_edge = any(
    np.take(lung, edge, axis=axis).any()
    for axis in range(3) for edge in (0, -1)
)

print("Computing 3D distance map...", flush=True)

# Pad with background so array edges have explicitly defined treatment.
padded = np.pad(lung, 1, mode="constant", constant_values=False)
distance = distance_transform_edt(padded, sampling=spacing)
distance = distance[1:-1, 1:-1, 1:-1].astype(np.float32)
del padded
distance[~lung] = 0

output = root / "Processed_Data" / "Distance_QC"
figures = root / "Results" / "QC"
output.mkdir(parents=True, exist_ok=True)
figures.mkdir(parents=True, exist_ok=True)

header = lung_img.header.copy()
header.set_data_dtype(np.float32)
header.set_slope_inter(1, 0)
map_path = output / f"{case}_lung_distance.nii.gz"
nib.save(nib.Nifti1Image(distance, lung_img.affine, header), map_path)

outside = int(np.count_nonzero(infection & ~lung))
report = {
    "case": case,
    "shape": list(ct.shape),
    "spacing": spacing.tolist(),
    "spatial_unit": spatial_unit,
    "max_distance": float(distance.max()),
    "lung_touches_image_edge": bool(touches_edge),
    "infection_voxels": int(infection.sum()),
    "infection_voxels_outside_lung": outside,
    "infection_outside_lung_percent": float(
        100 * outside / infection.sum()
    ),
    "definition": (
        "3D Euclidean distance from lung foreground voxel centres "
        "to nearest background voxel centre; zero outside lung."
    ),
    "limitations": (
        "Supplied lung mask, not independently validated. Includes all "
        "mask boundaries and padded scan edges; not a verified pleural "
        "surface distance. Spatial units require confirmation if unknown."
    ),
    "clinical_scope": "COVID infection technical demonstration, not contusion validation."
}
(output / f"{case}_distance_report.json").write_text(
    json.dumps(report, indent=2), encoding="utf-8"
)

# Choose three slices distributed across infection-bearing slices.
counts = infection.sum(axis=(0, 1))
positive = np.flatnonzero(counts)
selected = positive[
    [len(positive)//4, len(positive)//2, 3*len(positive)//4]
]

fig, axes = plt.subplots(3, 4, figsize=(15, 11))
limit = float(distance.max())

for r, z in enumerate(selected):
    def plane(array):
        return array[:, :, z].T

    axes[r, 0].imshow(plane(ct), cmap="gray", vmin=-1000, vmax=400,
                      origin="lower")
    axes[r, 1].imshow(plane(ct), cmap="gray", vmin=-1000, vmax=400,
                      origin="lower")
    axes[r, 1].contour(plane(lung), levels=[0.5],
                       colors="lime", linewidths=0.7)
    axes[r, 2].imshow(plane(ct), cmap="gray", vmin=-1000, vmax=400,
                      origin="lower")
    axes[r, 2].imshow(
        np.ma.masked_where(~plane(infection), plane(infection)),
        cmap="autumn", vmin=0, vmax=1, alpha=0.5, origin="lower"
    )
    im = axes[r, 3].imshow(
        np.ma.masked_where(~plane(lung), plane(distance)),
        cmap="viridis", vmin=0, vmax=limit, origin="lower"
    )
    for ax, title in zip(
        axes[r], ["CT", "Supplied lung boundary",
                  "Reference infection mask", "3D lung-boundary distance"]
    ):
        ax.set_title(f"{title} | slice {z}")
        ax.axis("off")

fig.colorbar(im, ax=axes[:, 3].tolist(), label=unit_label, shrink=0.75)
fig.suptitle("Technical verification on COVID CT - not model predictions")
fig.subplots_adjust(top=0.92, right=0.88, hspace=0.18, wspace=0.05)
figure_path = figures / f"{case}_distance_verification.png"
fig.savefig(figure_path, dpi=180, bbox_inches="tight")
plt.close(fig)

print(json.dumps(report, indent=2))
print("\nSaved distance map:", map_path)
print("Saved figure:", figure_path)
