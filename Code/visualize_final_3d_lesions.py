from pathlib import Path
from datetime import datetime
import json
import gc
import importlib.util

import numpy as np
import nibabel as nib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from matplotlib.patches import Patch
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

ROOT = Path(__file__).resolve().parents[1]

RUN = ROOT / "Results" / (
    "final_anatomical_quantification_20261126_221215_030207"
)

OUT = ROOT / "Results" / (
    "volumetric_visualization_" +
    datetime.now().strftime("%Y%m%d_%H%M%S_%f")
)

OUT.mkdir(parents=True, exist_ok=False)

CASES = [9, 10]

# ==========================================
# PART A: Spatial metadata audit
# ==========================================

audit = []

for number in CASES:

    case = f"coronacases_{number:03d}"

    paths = {
        "ct": ROOT / "archive/ct_scans" /
              f"coronacases_org_{number:03d}.nii",
        "lung": ROOT / "archive/lung_mask" /
                f"{case}.nii",
        "infection": ROOT / "archive/infection_mask" /
                     f"{case}.nii"
    }

    images = {
        key: nib.load(path)
        for key, path in paths.items()
    }

    ct = images["ct"]

    for key, image in images.items():

        matrix = image.affine[:3, :3]

        spacing = np.linalg.norm(
            matrix, axis=0
        )

        record = {
            "case": case,
            "image_type": key,
            "shape": list(image.shape),
            "spatial_unit":
                image.header.get_xyzt_units()[0],
            "spacing": spacing.tolist(),
            "header_pixdim":
                [float(v) for v in image.header.get_zooms()[:3]],
            "affine": image.affine.tolist(),
            "orientation":
                list(nib.aff2axcodes(image.affine)),
            "shape_matches_ct":
                image.shape == ct.shape,
            "affine_matches_ct":
                bool(np.allclose(
                    image.affine, ct.affine,
                    atol=1e-4, rtol=0
                )),
            "voxel_volume_header_units_cubed":
                float(abs(np.linalg.det(matrix)))
        }

        assert record["shape_matches_ct"]
        assert record["affine_matches_ct"]

        audit.append(record)

        print(json.dumps(record, indent=2))

(OUT / "spatial_unit_audit.json").write_text(
    json.dumps(audit, indent=2),
    encoding="utf-8"
)

print("\nSPATIAL UNIT AUDIT COMPLETE")

# ==========================================
# PART B: Marching cubes availability
# ==========================================

if importlib.util.find_spec("skimage") is None:

    print(
        "\nSCIKIT-IMAGE NOT INSTALLED. "
        "Metadata audit saved successfully."
    )

    print("Saved:", OUT)

    raise SystemExit(2)

from skimage.measure import marching_cubes

# ==========================================
# PART C: Surface reconstruction
# ==========================================

def create_mesh(mask, affine, stride):

    sampled = mask[
        ::stride, ::stride, ::stride
    ]

    if not sampled.any():
        return None

    padded = np.pad(
        sampled.astype(np.uint8),
        1, constant_values=0
    )

    vertices, faces, _, _ = marching_cubes(
        padded,
        level=0.5,
        step_size=1,
        allow_degenerate=False
    )

    # Remove padding and restore source-grid coordinates.
    vertices = (vertices - 1) * stride

    # Transform voxel coordinates to affine coordinates.
    vertices = nib.affines.apply_affine(
        affine, vertices
    )

    return vertices, faces


def add_mesh(ax, mesh, color, alpha):

    if mesh is None:
        return

    vertices, faces = mesh

    collection = Poly3DCollection(
        vertices[faces],
        facecolor=color,
        edgecolor="none",
        alpha=alpha
    )

    ax.add_collection3d(collection)


def set_geometry(ax, bounds):

    minimum, maximum = bounds

    center = (minimum + maximum) / 2
    extent = maximum - minimum

    extent = np.maximum(extent, 1)

    for axis, setter in enumerate([
        ax.set_xlim,
        ax.set_ylim,
        ax.set_zlim
    ]):

        setter(
            center[axis] - extent[axis]*0.55,
            center[axis] + extent[axis]*0.55
        )

    ax.set_box_aspect(extent)

    # Anterior-oriented oblique view.
    ax.view_init(elev=8, azim=80)

    ax.set_proj_type("ortho")
    ax.set_axis_off()


fig = plt.figure(
    figsize=(12, 8),
    facecolor="white",
    constrained_layout=True
)

mesh_records = []

for row, number in enumerate(CASES):

    case = f"coronacases_{number:03d}"

    lung_img = nib.load(
        ROOT / "archive/lung_mask" /
        f"{case}.nii"
    )

    lung = np.asarray(
        lung_img.dataobj
    ) > 0

    affine = lung_img.affine

    lung_mesh = create_mesh(
        lung, affine, stride=4
    )

    assert lung_mesh is not None

    bounds = (
        lung_mesh[0].min(axis=0),
        lung_mesh[0].max(axis=0)
    )

    del lung
    gc.collect()

    methods = [
        ("reference", "Reference"),
        ("anatomy", "Anatomical Swin"),
        ("proposed", "Proposed framework")
    ]

    for col, (method, label) in enumerate(methods):

        if method == "reference":

            path = ROOT / "archive/infection_mask" / (
                f"{case}.nii"
            )

        else:

            path = RUN / "NIfTI" / (
                f"{case}_{method}_segmentation.nii.gz"
            )

        image = nib.load(path)

        assert image.shape == lung_img.shape

        assert np.allclose(
            image.affine, affine,
            atol=1e-4, rtol=0
        )

        lesion = np.asarray(
            image.dataobj
        ) > 0

        lesion_mesh = create_mesh(
            lesion, affine, stride=2
        )

        ax = fig.add_subplot(
            2, 3, row*3+col+1,
            projection="3d"
        )

        add_mesh(
            ax, lung_mesh,
            "#A5B3C0", 0.10
        )

        add_mesh(
            ax, lesion_mesh,
            "#299D8F" if method == "reference"
            else "#D47B42",
            0.95
        )

        set_geometry(ax, bounds)

        ax.set_title(
            f"Case {number:03d} | {label}",
            fontsize=11
        )

        record = {
            "case": case,
            "method": method,
            "source_lesion_voxels":
                int(lesion.sum()),
            "lung_mesh_faces":
                int(len(lung_mesh[1])),
            "lesion_mesh_faces":
                int(len(lesion_mesh[1]))
                if lesion_mesh is not None else 0,
            "lung_display_stride": 4,
            "lesion_display_stride": 2
        }

        mesh_records.append(record)

        print(json.dumps(record), flush=True)

        del lesion, lesion_mesh, image
        gc.collect()

    del lung_mesh, lung_img
    gc.collect()

fig.legend(
    handles=[
        Patch(
            facecolor="#A5B3C0",
            alpha=0.3,
            label="Supplied lung surface"
        ),
        Patch(
            facecolor="#299D8F",
            label="Reference lesion"
        ),
        Patch(
            facecolor="#D47B42",
            label="Predicted lesion"
        )
    ],
    loc="lower center",
    ncol=3,
    frameon=False
)

fig.savefig(
    OUT / "volumetric_lesion_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

protocol = {
    "method": "Marching cubes at isovalue 0.5",
    "coordinate_system": "Source NIfTI affine",
    "lung_display_stride": 4,
    "lesion_display_stride": 2,
    "display_only_downsampling": True,
    "metrics_computed_from_mesh": False,
    "physical_volume_reported": False,
    "view_elevation": 8,
    "view_azimuth": 80,
    "cases": CASES,
    "mesh_records": mesh_records,
    "scope": "COVID supporting experiment"
}

(OUT / "visualization_protocol.json").write_text(
    json.dumps(protocol, indent=2),
    encoding="utf-8"
)

print("\n3D VOLUMETRIC VISUALIZATION COMPLETE")
print("Panels:", len(mesh_records))
print("Saved:", OUT)

