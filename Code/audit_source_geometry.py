from pathlib import Path
import json
import numpy as np
import nibabel as nib

ROOT = Path(__file__).resolve().parents[1]

records = []

for number in (7, 8, 9, 10):

    case = f"coronacases_{number:03d}"

    source = ROOT / "archive/ct_scans" / (
        f"coronacases_org_{number:03d}.nii"
    )

    processed = ROOT / (
        "Processed_Data/CoronaCases128"
    ) / f"{case}.npz"

    image = nib.load(source)

    affine = image.affine
    axes = nib.aff2axcodes(affine)

    spacing = np.linalg.norm(
        affine[:3, :3], axis=0
    )

    spatial_unit, temporal_unit = (
        image.header.get_xyzt_units()
    )

    qform, qcode = image.get_qform(coded=True)
    sform, scode = image.get_sform(coded=True)

    with np.load(processed) as f:

        stored_affine = f["original_affine"]
        stored_shape = f["original_shape"]
        slices = f["source_slice_indices"]

        processed_shape = f["ct"].shape

    affine_match = bool(np.allclose(
        affine, stored_affine,
        atol=1e-6, rtol=0
    ))

    shape_match = bool(np.array_equal(
        image.shape, stored_shape
    ))

    slice_match = bool(np.array_equal(
        slices, np.arange(image.shape[2])
    ))

    assert affine_match
    assert shape_match
    assert slice_match

    unit_conversion = {
        "mm": 1.0,
        "meter": 1000.0,
        "micron": 0.001
    }

    voxel_volume_ml = None

    if spatial_unit in unit_conversion:

        factor = unit_conversion[spatial_unit]

        voxel_volume_ml = float(
            abs(np.linalg.det(affine[:3, :3]))
            * factor**3 / 1000
        )

    record = {
        "case": case,
        "source_shape": list(image.shape),
        "processed_shape": list(processed_shape),
        "source_axis_codes": list(axes),
        "processed_axis_codes": [
            axes[2], axes[1], axes[0]
        ],
        "affine": affine.tolist(),
        "spacing_header_units": spacing.tolist(),
        "spatial_unit": spatial_unit,
        "qform_code": int(qcode),
        "sform_code": int(scode),
        "qform_sform_agreement": (
            bool(np.allclose(
                qform, sform, atol=1e-4
            ))
            if qcode and scode else None
        ),
        "source_affine_preserved": affine_match,
        "source_shape_preserved": shape_match,
        "source_slice_order_preserved": slice_match,
        "header_implied_voxel_volume_ml":
            voxel_volume_ml
    }

    records.append(record)

    print(json.dumps(record, indent=2))

OUT = ROOT / "Final_Deliverables/Protocols"
OUT.mkdir(parents=True, exist_ok=True)

(OUT / "source_geometry_audit.json").write_text(
    json.dumps(records, indent=2),
    encoding="utf-8"
)

print("\nSOURCE GEOMETRY AUDIT COMPLETE")
print("Cases verified:", len(records))
print("Saved:", OUT / "source_geometry_audit.json")

