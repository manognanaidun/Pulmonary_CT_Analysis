from pathlib import Path
from datetime import datetime
import json
import csv
import gc

import numpy as np
import nibabel as nib
import torch
import torch.nn.functional as F

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]

torch.set_num_threads(4)

runs = sorted(
    p for p in (ROOT / "Results").glob(
        "final_3d_reserved_evaluation_*"
    )
    if (p / "summary.json").exists()
)

assert runs
RUN = runs[-1]

summary = json.loads(
    (RUN / "summary.json").read_text(
        encoding="utf-8-sig"
    )
)

assert summary["model_case_evaluations"] == 34

OUT = ROOT / "Results" / (
    "final_anatomical_quantification_" +
    datetime.now().strftime("%Y%m%d_%H%M%S_%f")
)

OUT.mkdir(parents=True, exist_ok=False)
(OUT / "NIfTI").mkdir()

METHODS = [
    "unet", "supervised", "ssl",
    "anatomy", "proposed"
]

CASES = [9, 10]

rows = []
regional = []
geometry = []


def percent(a, b):
    return float(100*a/b) if b else None


def save_csv(name, records):

    with (OUT / name).open(
        "w", newline="", encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f, fieldnames=list(records[0])
        )

        writer.writeheader()
        writer.writerows(records)


def restore_probability(prob, shape, threshold):

    assert prob.shape[0] == shape[2]

    result = np.zeros(
        shape, dtype=bool
    )

    # Chunked interpolation limits laptop memory use.
    for start in range(0, prob.shape[0], 8):

        end = min(start+8, prob.shape[0])

        tensor = torch.from_numpy(
            prob[start:end].astype(np.float32)
        )[:, None]

        resized = F.interpolate(
            tensor,
            size=(shape[1], shape[0]),
            mode="bilinear",
            align_corners=False
        )[:, 0].numpy()

        result[:, :, start:end] = (
            resized >= threshold
        ).transpose(2, 1, 0)

    return result


def evaluate(case, method, pred, target, lung):

    tp = int(np.count_nonzero(pred & target))
    fp = int(np.count_nonzero(pred & ~target))
    fn = int(np.count_nonzero(~pred & target))

    inside = int(np.count_nonzero(pred & lung))
    ref_inside = int(np.count_nonzero(target & lung))

    lung_count = int(lung.sum())

    burden = percent(inside, lung_count)
    ref_burden = percent(ref_inside, lung_count)

    row = {
        "case": case,
        "method": method,
        "source_grid_dice":
            2*tp/max(2*tp+fp+fn, 1),
        "source_grid_iou":
            tp/max(tp+fp+fn, 1),
        "predicted_voxels": int(pred.sum()),
        "reference_voxels": int(target.sum()),
        "intralung_voxels": inside,
        "reference_intralung_voxels": ref_inside,
        "predicted_burden_percent": burden,
        "reference_burden_percent": ref_burden,
        "absolute_burden_error_pp":
            abs(burden-ref_burden),
        "outside_lung_percent":
            percent(
                np.count_nonzero(pred & ~lung),
                pred.sum()
            )
    }

    rows.append(row)

    print(json.dumps(row), flush=True)


def regional_record(
    case, method, name,
    lesion_count, lung_count,
    total_inside
):

    regional.append({
        "case": case,
        "method": method,
        "region": name,
        "region_lung_voxels": int(lung_count),
        "region_lesion_voxels": int(lesion_count),
        "regional_burden_percent":
            percent(lesion_count, lung_count),
        "lesion_distribution_percent":
            percent(lesion_count, total_inside)
    })


def quantify_regions(
    case, method, mask, lung,
    midline, thirds
):

    inside = mask & lung
    total_inside = int(inside.sum())

    # Increasing source axis 0 points left.
    for name, region in [
        ("right_midline_proxy", slice(0, midline)),
        ("left_midline_proxy", slice(midline, None))
    ]:

        regional_record(
            case, method, name,
            inside[region, :, :].sum(),
            lung[region, :, :].sum(),
            total_inside
        )

    # Increasing source axis 2 points superiorly.
    for name, section in zip(
        ["inferior", "middle", "superior"],
        thirds
    ):

        region = slice(
            int(section[0]),
            int(section[-1])+1
        )

        regional_record(
            case, method, name,
            inside[:, :, region].sum(),
            lung[:, :, region].sum(),
            total_inside
        )

    del inside


manifest = json.loads(
    (ROOT / "Final_Deliverables/Protocols/"
     "frozen_3d_evaluation_manifest.json")
    .read_text(encoding="utf-8-sig")
)

for number in CASES:

    case = f"coronacases_{number:03d}"

    print(
        f"\n===== SOURCE GRID {case} =====",
        flush=True
    )

    ct_img = nib.load(
        ROOT / "archive/ct_scans" /
        f"coronacases_org_{number:03d}.nii"
    )

    lung_img = nib.load(
        ROOT / "archive/lung_mask" /
        f"{case}.nii"
    )

    target_img = nib.load(
        ROOT / "archive/infection_mask" /
        f"{case}.nii"
    )

    assert nib.aff2axcodes(ct_img.affine) == (
        "L", "A", "S"
    )

    for image in (lung_img, target_img):

        assert image.shape == ct_img.shape

        assert np.allclose(
            image.affine, ct_img.affine,
            atol=1e-4, rtol=0
        )

    lung = np.asarray(lung_img.dataobj) > 0
    target = np.asarray(target_img.dataobj) > 0

    assert lung.any()

    # Geometric midpoint of bilateral lung extent.
    # This is a proxy, not a true individual-lung mask.
    occupied_x = np.flatnonzero(
        lung.any(axis=(1,2))
    )

    midline = int(
        (occupied_x[0]+occupied_x[-1]+1)//2
    )

    occupied_z = np.flatnonzero(
        lung.any(axis=(0,1))
    )

    thirds = np.array_split(
        np.arange(
            occupied_z[0],
            occupied_z[-1]+1
        ),
        3
    )

    assert all(len(s) > 0 for s in thirds)

    geometry.append({
        "case": case,
        "source_shape": list(ct_img.shape),
        "source_axes": ["L", "A", "S"],
        "midline_proxy_index": midline,
        "lung_slice_extent": [
            int(occupied_z[0]),
            int(occupied_z[-1])
        ],
        "slice_thirds": [
            [int(s[0]), int(s[-1])]
            for s in thirds
        ],
        "spatial_unit":
            ct_img.header.get_xyzt_units()[0]
    })

    quantify_regions(
        case, "reference", target,
        lung, midline, thirds
    )

    for method in METHODS:

        spec = next(
            m for m in manifest["models"]
            if m["method"] == method
            and m["labeled_cases"] == 6
        )

        with np.load(
            RUN / "Predictions" /
            f"{method}_6cases_{case}.npz"
        ) as f:

            probability = f["probability"]
            saved_prediction = f["prediction"] > 0

        assert np.isfinite(probability).all()

        assert np.array_equal(
            probability >= spec["threshold"],
            saved_prediction
        )

        del saved_prediction

        pred = restore_probability(
            probability,
            ct_img.shape,
            spec["threshold"]
        )

        del probability

        evaluate(
            case, method, pred, target, lung
        )

        quantify_regions(
            case, method, pred, lung,
            midline, thirds
        )

        header = ct_img.header.copy()
        header.set_data_dtype(np.uint8)
        header.set_slope_inter(1.0, 0.0)

        output_image = nib.Nifti1Image(
            pred.astype(np.uint8),
            ct_img.affine,
            header
        )

        output_path = (
            OUT / "NIfTI" /
            f"{case}_{method}_segmentation.nii.gz"
        )

        nib.save(output_image, output_path)

        # Verify exported dimensions and geometry.
        check = nib.load(output_path)

        assert check.shape == ct_img.shape

        assert np.allclose(
            check.affine,
            ct_img.affine,
            atol=1e-5, rtol=0
        )

        assert np.array_equal(
            np.asarray(check.dataobj) > 0,
            pred
        )

        del pred, output_image, check

        save_csv(
            "source_grid_metrics.csv", rows
        )

        save_csv(
            "anatomical_regional_metrics.csv",
            regional
        )

        gc.collect()

    del lung, target
    gc.collect()

assert len(rows) == 10
assert len(regional) == 60

# Regional distribution comparison.
styles = {
    "reference": ("Reference", "#222222"),
    "supervised": ("Supervised Swin", "#3976A8"),
    "anatomy": ("Anatomical Swin", "#888888"),
    "proposed": ("Proposed framework", "#299D8F")
}

fig, axes = plt.subplots(
    2, 2, figsize=(11,7),
    constrained_layout=True
)

for i, number in enumerate(CASES):

    case = f"coronacases_{number:03d}"

    for j, names in enumerate([
        ["right_midline_proxy", "left_midline_proxy"],
        ["inferior", "middle", "superior"]
    ]):

        ax = axes[i,j]
        x = np.arange(len(names))
        width = 0.18

        for k, (method, style) in enumerate(
            styles.items()
        ):

            label, color = style

            values = []

            for region in names:

                record = next(
                    r for r in regional
                    if r["case"] == case
                    and r["method"] == method
                    and r["region"] == region
                )

                value = record[
                    "lesion_distribution_percent"
                ]

                values.append(
                    value if value is not None
                    else np.nan
                )

            ax.bar(
                x+(k-1.5)*width,
                values, width,
                color=color, label=label
            )

        ax.set_xticks(
            x,
            ["Right proxy", "Left proxy"]
            if j == 0 else
            ["Inferior", "Middle", "Superior"]
        )

        ax.set_ylim(0,100)
        ax.set_ylabel("Lesion distribution (%)")

        ax.set_title(
            f"Case {number:03d} | " +
            ("Laterality proxy" if j == 0
             else "Craniocaudal thirds")
        )

        ax.spines[
            ["top", "right"]
        ].set_visible(False)

        ax.text(
            -0.10, 1.04,
            "ABCD"[i*2+j],
            transform=ax.transAxes,
            fontsize=12, fontweight="bold"
        )

axes[0,0].legend(
    frameon=False, fontsize=8
)

for ext in ("png", "pdf"):

    fig.savefig(
        OUT / f"anatomical_distribution.{ext}",
        dpi=600, bbox_inches="tight"
    )

plt.close(fig)

protocol = {
    "prediction_source":
        RUN.relative_to(ROOT).as_posix(),
    "geometry": geometry,
    "reconstruction":
        "Bilinear probability interpolation, then frozen threshold",
    "evaluation_grid": "Original NIfTI voxel grid",
    "laterality":
        "Geometric bilateral lung midpoint proxy",
    "craniocaudal":
        "Three equal slice-index sections of lung extent",
    "physical_volume_ml_reported": False,
    "reason":
        "Source spatial units are unknown",
    "threshold_changes": False,
    "training_performed": False,
    "scope": "COVID supporting experiment"
}

(OUT / "protocol.json").write_text(
    json.dumps(protocol, indent=2),
    encoding="utf-8"
)

print("\nFINAL ANATOMICAL QUANTIFICATION COMPLETE")
print("Source-grid evaluations:", len(rows))
print("Regional measurements:", len(regional))
print("NIfTI exports:", len(list(
    (OUT / "NIfTI").glob("*.nii.gz")
)))
print("Physical volume in mL: NOT REPORTED")
print("Saved:", OUT)

