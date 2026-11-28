import csv
import json
import hashlib
from pathlib import Path
from collections import defaultdict

import numpy as np
import pydicom
import torch
from torch.nn.functional import interpolate

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.path import Path as PolygonPath

ROOT = Path(__file__).resolve().parents[1]

OUT = ROOT / "Processed_Data" / "RICORD_External128"
OUT.mkdir(parents=True, exist_ok=True)

ANNOTATIONS = (
    ROOT / "01_Raw_Data/RICORD_1A" /
    "MIDRC-RICORD-1a_annotations_labelgroup_all_2020-Dec-8.json"
)

METADATA = Path.home() / "Downloads/metadata/metadata.csv"

PATIENTS = [
    "000082",
    "000421",
    "000906",
    "000800"
]

DESCRIPTIONS = {
    "ROUTINE CHEST NON-CON",
    "CHEST WITHOUT CONTRAST"
}

torch.set_num_threads(4)

with METADATA.open(
    encoding="utf-8-sig", newline=""
) as f:
    metadata = list(csv.DictReader(f))

with ANNOTATIONS.open(
    encoding="utf-8-sig"
) as f:
    project = json.load(f)

label_ids = {
    label["id"]
    for group in project["labelGroups"]
    if group["name"] == "Team 1"
    for label in group["labels"]
    if label["name"] == "Infectious opacity"
    and label["type"] == "LOCAL"
}

assert label_ids, "No matching annotation labels."

annotations = defaultdict(
    lambda: defaultdict(list)
)

for dataset in project["datasets"]:
    for a in dataset["annotations"]:
        if a.get("labelId") in label_ids:
            annotations[
                a["SeriesInstanceUID"]
            ][a["SOPInstanceUID"]].append(a)

records = []

def resize(volume, nearest=False):

    tensor = torch.from_numpy(
        volume.astype(np.float32)
    )[:, None]

    if nearest:
        result = interpolate(
            tensor, size=(128, 128),
            mode="nearest"
        )
    else:
        result = interpolate(
            tensor, size=(128, 128),
            mode="bilinear",
            align_corners=False
        )

    return result[:, 0].numpy()


def process_patient(number):

    patient = (
        "MIDRC-RICORD-1A-419639-" + number
    )

    candidates = [
        r for r in metadata
        if r["PatientID"] == patient
        and r["SeriesDescription"].upper()
            in DESCRIPTIONS
        and r["completion_status"].lower()
            == "success"
        and r["SeriesInstanceUID"] in annotations
    ]

    if len(candidates) != 1:
        raise RuntimeError(
            f"Expected one annotated non-contrast series; "
            f"found {len(candidates)}"
        )

    row = candidates[0]
    series_uid = row["SeriesInstanceUID"]
    by_uid = annotations[series_uid]

    images = {}

    for path in Path(
        row["S5cmdManifestPath"]
    ).rglob("*"):

        if not path.is_file():
            continue

        try:
            ds = pydicom.dcmread(
                path, stop_before_pixels=True
            )
        except pydicom.errors.InvalidDicomError:
            continue

        if str(
            getattr(ds, "SeriesInstanceUID", "")
        ) != series_uid:
            continue

        uid = str(ds.SOPInstanceUID)

        if uid in images:
            raise RuntimeError("Duplicate SOP UID.")

        images[uid] = (path, ds)

    assert images, "No local DICOM images."

    missing = set(by_uid) - set(images)

    if missing:
        raise RuntimeError(
            f"Missing {len(missing)} annotated images."
        )

    first = next(iter(images.values()))[1]

    orientation = np.asarray(
        first.ImageOrientationPatient,
        dtype=float
    )

    normal = np.cross(
        orientation[:3], orientation[3:]
    )

    normal /= np.linalg.norm(normal)

    spacing = np.asarray(
        first.PixelSpacing, dtype=float
    )

    height = int(first.Rows)
    width = int(first.Columns)

    def position(uid):
        ds = images[uid][1]
        return float(np.dot(
            ds.ImagePositionPatient, normal
        ))

    uids = sorted(images, key=position)

    positions = np.asarray([
        position(uid) for uid in uids
    ])

    gaps = np.diff(positions)

    assert len(gaps) > 0
    assert np.all(gaps > 0)

    median_spacing = float(np.median(gaps))

    regular_spacing = bool(
        np.allclose(
            gaps, median_spacing,
            atol=0.05, rtol=0.02
        )
    )

    yy, xx = np.mgrid[:height, :width]

    points = np.column_stack(
        (xx.ravel(), yy.ravel())
    )

    ct128 = np.empty(
        (len(uids), 128, 128),
        dtype=np.float32
    )

    masks = []
    annotated_indices = []
    polygon_count = 0

    for index, uid in enumerate(uids):

        path, header = images[uid]

        assert np.allclose(
            header.ImageOrientationPatient,
            orientation, atol=1e-5, rtol=0
        )

        assert np.allclose(
            header.PixelSpacing,
            spacing, atol=1e-5, rtol=0
        )

        assert (
            int(header.Rows),
            int(header.Columns)
        ) == (height, width)

        ds = pydicom.dcmread(path)

        hu = (
            ds.pixel_array.astype(np.float32)
            * float(ds.RescaleSlope)
            + float(ds.RescaleIntercept)
        )

        assert np.isfinite(hu).all()

        normalized = (
            np.clip(hu, -1000, 400) + 1000
        ) / 1400

        ct128[index] = resize(
            normalized[None]
        )[0]

        if uid not in by_uid:
            continue

        mask = np.zeros(
            (height, width), dtype=bool
        )

        for a in by_uid[uid]:

            assert (
                a["height"], a["width"]
            ) == (height, width)

            vertices = np.asarray(
                a["data"]["vertices"],
                dtype=float
            )

            assert vertices.ndim == 2
            assert vertices.shape[1] == 2
            assert len(vertices) >= 3
            assert np.isfinite(vertices).all()

            assert vertices[:, 0].min() >= 0
            assert vertices[:, 0].max() <= width-1
            assert vertices[:, 1].min() >= 0
            assert vertices[:, 1].max() <= height-1

            polygon = PolygonPath(
                np.vstack([
                    vertices, vertices[0]
                ])
            )

            filled = polygon.contains_points(
                points
            ).reshape(height, width)

            assert filled.any()

            mask |= filled
            polygon_count += 1

        masks.append(mask.astype(np.uint8))
        annotated_indices.append(index)

    masks = np.asarray(masks, dtype=np.uint8)

    annotated_indices = np.asarray(
        annotated_indices, dtype=np.int32
    )

    assert len(masks) > 0

    # Verify exact agreement with the previously
    # generated masks for patient 000082.
    existing_agreement = None

    if number == "000082":

        old_path = (
            ROOT / "Processed_Data/RICORD_QC" /
            patient /
            "team1_infectious_opacity_annotated_slices.npz"
        )

        with np.load(
            old_path, allow_pickle=False
        ) as old:

            assert np.array_equal(
                old["sop_instance_uids"],
                np.asarray(uids)[annotated_indices]
            )

            existing_agreement = bool(
                np.array_equal(old["masks"], masks)
            )

        assert existing_agreement, (
            "Existing mask verification failed."
        )

    masks128 = (
        resize(masks, nearest=True) > 0.5
    ).astype(np.uint8)

    annotated = np.zeros(
        len(uids), dtype=bool
    )

    annotated[annotated_indices] = True

    np.savez_compressed(
        OUT / f"ricord_{number}.npz",
        ct=ct128,
        annotated_masks=masks128,
        source_annotated_masks=masks,
        annotated_indices=annotated_indices,
        annotation_available=annotated,
        sop_instance_uids=np.asarray(uids),
        positions_mm=positions,
        pixel_spacing_mm=spacing,
        slice_spacing_mm=median_spacing,
        source_shape=np.asarray([
            len(uids), height, width
        ])
    )

    # Dataset quality-control figure.
    selected = np.linspace(
        0, len(masks)-1, 3,
        dtype=int
    )

    fig, axes = plt.subplots(
        3, 3, figsize=(9, 9)
    )

    for r, k in enumerate(selected):

        index = annotated_indices[k]
        image = ct128[index]
        mask = masks128[k]

        axes[r, 0].imshow(
            image, cmap="gray", vmin=0, vmax=1
        )

        axes[r, 1].imshow(
            mask, cmap="gray", vmin=0, vmax=1
        )

        axes[r, 2].imshow(
            image, cmap="gray", vmin=0, vmax=1
        )

        axes[r, 2].imshow(
            np.ma.masked_where(mask == 0, mask),
            cmap="spring",
            vmin=0, vmax=1, alpha=0.45
        )

        for ax, title in zip(
            axes[r],
            ["CT", "Reference mask", "Overlay"]
        ):
            ax.set_title(
                f"{title} | Slice {index}"
            )
            ax.axis("off")

    fig.suptitle(f"RICORD {number}")
    fig.tight_layout()

    fig.savefig(
        OUT / f"ricord_{number}_qc.png",
        dpi=300, bbox_inches="tight"
    )

    plt.close(fig)

    return {
        "patient": patient,
        "series_uid": series_uid,
        "ct_slices": len(uids),
        "annotated_slices": len(masks),
        "unannotated_slices":
            len(uids)-len(masks),
        "polygon_count": polygon_count,
        "source_foreground_pixels":
            int(masks.sum()),
        "resized_foreground_pixels":
            int(masks128.sum()),
        "pixel_spacing_mm": spacing.tolist(),
        "slice_spacing_mm": median_spacing,
        "regular_slice_spacing": regular_spacing,
        "existing_mask_exact_agreement":
            existing_agreement,
        "status": "complete"
    }


for number in PATIENTS:

    print(
        f"\n===== RICORD {number} =====",
        flush=True
    )

    try:
        record = process_patient(number)
    except Exception as error:
        record = {
            "patient": number,
            "status": "failed",
            "reason": str(error)
        }

    records.append(record)

    print(
        json.dumps(record, indent=2),
        flush=True
    )

complete = [
    r for r in records
    if r["status"] == "complete"
]

summary = {
    "patients_attempted": len(PATIENTS),
    "patients_prepared": len(complete),
    "total_ct_slices": sum(
        r["ct_slices"] for r in complete
    ),
    "total_annotated_slices": sum(
        r["annotated_slices"] for r in complete
    ),
    "annotation_group": "Team 1",
    "target": "Infectious opacity",
    "annotation_sha256": hashlib.sha256(
        ANNOTATIONS.read_bytes()
    ).hexdigest(),
    "ct_preprocessing":
        "Clip [-1000,400], normalize, bilinear resize",
    "mask_preprocessing":
        "Polygon rasterization, nearest-neighbor resize",
    "unannotated_slice_policy":
        "Unknown reference, excluded from evaluation",
    "scope": "External infectious-opacity evaluation",
    "records": records
}

(OUT / "dataset_manifest.json").write_text(
    json.dumps(summary, indent=2),
    encoding="utf-8"
)

print("\nRICORD DATASET PREPARATION COMPLETE")
print(json.dumps(summary, indent=2))
print("Saved:", OUT)

if not complete:
    raise RuntimeError("No patients prepared.")

