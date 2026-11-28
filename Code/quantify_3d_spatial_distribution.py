from pathlib import Path
from datetime import datetime
import json
import csv

import numpy as np
from scipy import ndimage
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "Processed_Data/CoronaCases128"

runs = sorted(
    (ROOT / "Results").glob(
        "final_3d_reserved_evaluation_*"
    )
)

runs = [
    p for p in runs
    if (p / "summary.json").exists()
]

assert runs, "No completed evaluation found"

RUN = runs[-1]

summary = json.loads(
    (RUN / "summary.json").read_text(
        encoding="utf-8-sig"
    )
)

assert summary["model_case_evaluations"] == 34

OUT = ROOT / "Results" / (
    "spatial_quantification_" +
    datetime.now().strftime("%Y%m%d_%H%M%S_%f")
)

OUT.mkdir(parents=True, exist_ok=False)

CASES = [
    "coronacases_009",
    "coronacases_010"
]

METHODS = [
    "unet", "supervised", "ssl",
    "anatomy", "proposed"
]

rows = []
regional_rows = []
slice_rows = []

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

def quantify(case, method, mask, lung, distance):

    inside = mask & lung

    # 26-connected components in 3D.
    components, count = ndimage.label(
        inside,
        structure=np.ones((3,3,3), dtype=np.uint8)
    )

    sizes = np.bincount(
        components.ravel()
    )[1:]

    row = {
        "case": case,
        "method": method,
        "total_lesion_voxels": int(mask.sum()),
        "intralung_lesion_voxels": int(inside.sum()),
        "lung_voxels": int(lung.sum()),
        "intralung_burden_percent":
            percent(inside.sum(), lung.sum()),
        "outside_lung_percent":
            percent((mask & ~lung).sum(), mask.sum()),
        "connected_components_26": int(count),
        "largest_component_voxels":
            int(sizes.max()) if sizes.size else 0,
        "mean_normalized_boundary_distance":
            float(distance[inside].mean())
            if inside.any() else None
    }

    rows.append(row)

    # Split the lung-bearing slice extent
    # into three equal index-space regions.
    occupied = np.flatnonzero(
        lung.any(axis=(1,2))
    )

    assert occupied.size >= 3

    sections = np.array_split(
        np.arange(occupied[0], occupied[-1]+1),
        3
    )

    for index, section in enumerate(sections, 1):

        region = np.zeros_like(lung)
        region[section] = lung[section]

        regional_rows.append({
            "case": case,
            "method": method,
            "region_type": "slice_index_thirds",
            "region": f"third_{index}",
            "region_lung_voxels": int(region.sum()),
            "region_lesion_voxels":
                int((inside & region).sum()),
            "regional_burden_percent":
                percent(
                    (inside & region).sum(),
                    region.sum()
                ),
            "lesion_distribution_percent":
                percent(
                    (inside & region).sum(),
                    inside.sum()
                )
        })

    # Operational peripheral/central definition:
    # lowest quartile of lung distance values.
    cutoff = float(
        np.quantile(distance[lung], 0.25)
    )

    peripheral = lung & (distance <= cutoff)
    central = lung & ~peripheral

    for name, region in [
        ("peripheral", peripheral),
        ("central", central)
    ]:

        regional_rows.append({
            "case": case,
            "method": method,
            "region_type": "boundary_distance_quartile",
            "region": name,
            "region_lung_voxels": int(region.sum()),
            "region_lesion_voxels":
                int((inside & region).sum()),
            "regional_burden_percent":
                percent(
                    (inside & region).sum(),
                    region.sum()
                ),
            "lesion_distribution_percent":
                percent(
                    (inside & region).sum(),
                    inside.sum()
                )
        })

    for z in range(mask.shape[0]):

        slice_rows.append({
            "case": case,
            "method": method,
            "slice": z,
            "lung_voxels": int(lung[z].sum()),
            "lesion_voxels": int(inside[z].sum()),
            "burden_percent":
                percent(
                    inside[z].sum(),
                    lung[z].sum()
                )
        })

    print(json.dumps(row), flush=True)


for case in CASES:

    with np.load(DATA / f"{case}.npz") as f:

        lung = f["lung"] > 0
        target = f["target"] > 0
        distance = f["distance"].astype(np.float32)

    assert lung.shape == target.shape == distance.shape
    assert lung.any()
    assert np.isfinite(distance).all()

    quantify(
        case, "reference",
        target, lung, distance
    )

    for method in METHODS:

        with np.load(
            RUN / "Predictions" /
            f"{method}_6cases_{case}.npz"
        ) as f:

            pred = f["prediction"] > 0

        assert pred.shape == target.shape

        quantify(
            case, method,
            pred, lung, distance
        )

save_csv("lesion_quantification.csv", rows)
save_csv("regional_quantification.csv", regional_rows)
save_csv("slice_burden.csv", slice_rows)

# Publication figure: slice-wise lesion distribution.
fig, axes = plt.subplots(
    1,2, figsize=(10,4),
    constrained_layout=True
)

styles = {
    "reference": ("Reference", "#222222"),
    "supervised": ("Supervised Swin", "#3976A8"),
    "anatomy": ("Anatomical Swin", "#888888"),
    "proposed": ("Proposed framework", "#299D8F")
}

for ax, case in zip(axes, CASES):

    for method, (label, color) in styles.items():

        selected = [
            r for r in slice_rows
            if r["case"] == case
            and r["method"] == method
        ]

        ax.plot(
            [r["slice"] for r in selected],
            [r["lesion_voxels"] for r in selected],
            label=label,
            color=color,
            linewidth=1.5
        )

    ax.set_title(f"Case {case[-3:]}")
    ax.set_xlabel("Slice index")
    ax.set_ylabel("Intralung lesion voxels")
    ax.spines[["top","right"]].set_visible(False)

axes[0].legend(frameon=False, fontsize=8)

fig.savefig(
    OUT / "slice_lesion_distribution.png",
    dpi=600, bbox_inches="tight"
)

fig.savefig(
    OUT / "slice_lesion_distribution.pdf",
    bbox_inches="tight"
)

plt.close(fig)

# Publication figure: peripheral/central distribution.
fig, axes = plt.subplots(
    1,2, figsize=(10,4),
    constrained_layout=True
)

for ax, case in zip(axes, CASES):

    methods = list(styles)
    peripheral = []
    central = []

    for method in methods:

        selected = [
            r for r in regional_rows
            if r["case"] == case
            and r["method"] == method
            and r["region_type"] ==
                "boundary_distance_quartile"
        ]

        p = next(
            r["lesion_distribution_percent"]
            for r in selected
            if r["region"] == "peripheral"
        )

        c = next(
            r["lesion_distribution_percent"]
            for r in selected
            if r["region"] == "central"
        )

        peripheral.append(
            p if p is not None else np.nan
        )

        central.append(
            c if c is not None else np.nan
        )

    x = np.arange(len(methods))

    ax.bar(
        x, peripheral,
        label="Peripheral", color="#3976A8"
    )

    ax.bar(
        x, central,
        bottom=peripheral,
        label="Central", color="#D47B42"
    )

    ax.set_xticks(
        x,
        [styles[m][0] for m in methods],
        rotation=20,
        ha="right"
    )

    ax.set_title(f"Case {case[-3:]}")
    ax.set_ylabel("Intralung lesion distribution (%)")
    ax.set_ylim(0,105)
    ax.spines[["top","right"]].set_visible(False)

axes[0].legend(frameon=False, fontsize=8)

fig.savefig(
    OUT / "peripheral_central_distribution.png",
    dpi=600, bbox_inches="tight"
)

fig.savefig(
    OUT / "peripheral_central_distribution.pdf",
    bbox_inches="tight"
)

plt.close(fig)

protocol = {
    "source": RUN.relative_to(ROOT).as_posix(),
    "cases": CASES,
    "evaluation_grid": "128x128, all slices",
    "component_connectivity": 26,
    "peripheral_definition":
        "Lowest quartile of supplied lung distance values",
    "central_definition":
        "Remaining intralung voxels",
    "regional_definition":
        "Three equal slice-index sections of lung extent",
    "physical_volume_reported": False,
    "anatomical_orientation_verified": False,
    "training_performed": False,
    "threshold_changes": False,
    "scope": "COVID supporting experiment"
}

(OUT / "protocol.json").write_text(
    json.dumps(protocol, indent=2),
    encoding="utf-8"
)

print("\nSPATIAL QUANTIFICATION COMPLETE")
print("Case-method records:", len(rows))
print("Regional records:", len(regional_rows))
print("Saved:", OUT)

