from pathlib import Path
import json
import hashlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[1]
folder = root / "Processed_Data/CoronaCases128"
files = sorted(folder.glob("coronacases_*.npz"))
if len(files) != 10:
    raise RuntimeError("Expected ten processed cases.")

fig, axes = plt.subplots(10, 4, figsize=(12, 25))
report = []
hashes = {}

for row, path in enumerate(files):
    with np.load(path, allow_pickle=False) as data:
        arrays = {k: data[k] for k in ("ct", "lung", "target", "distance")}
        shape = arrays["ct"].shape
        for key, array in arrays.items():
            if array.shape != shape or not np.isfinite(array).all():
                raise RuntimeError(f"{path.name}: invalid {key}.")
            if array.min() < 0 or array.max() > 1:
                raise RuntimeError(f"{path.name}: {key} outside [0,1].")
        for key in ("lung", "target"):
            if not np.isin(arrays[key], [0, 1]).all():
                raise RuntimeError(f"{path.name}: nonbinary {key}.")

        ct = arrays["ct"]
        digest = hashlib.sha256(ct.tobytes()).hexdigest()
        if digest in hashes:
            raise RuntimeError(
                f"Identical processed CTs: {path.name} and {hashes[digest]}"
            )
        hashes[digest] = path.name

        # Representative positive slice for input QC only.
        counts = arrays["target"].sum(axis=(1, 2))
        positive = np.flatnonzero(counts)
        if not len(positive):
            raise RuntimeError(f"{path.name}: empty resized target.")
        z = int(positive[len(positive)//2])

        axes[row, 0].imshow(ct[z], cmap="gray", vmin=0, vmax=1)
        axes[row, 1].imshow(ct[z], cmap="gray", vmin=0, vmax=1)
        axes[row, 1].contour(
            arrays["lung"][z], levels=[0.5], colors="lime", linewidths=0.6
        )
        axes[row, 2].imshow(ct[z], cmap="gray", vmin=0, vmax=1)
        axes[row, 2].imshow(
            np.ma.masked_where(
                arrays["target"][z] == 0, arrays["target"][z]
            ),
            cmap="autumn", alpha=0.5, vmin=0, vmax=1
        )
        axes[row, 3].imshow(
            arrays["distance"][z], cmap="viridis", vmin=0, vmax=1
        )

        for ax, title in zip(
            axes[row], ["CT", "Reference lung", "Reference infection",
                        "Normalized distance"]
        ):
            ax.set_title(title, fontsize=9)
            ax.set_xticks([])
            ax.set_yticks([])
        axes[row, 0].set_ylabel(
            f"{path.stem}\nslice {z}", fontsize=8
        )

        report.append({
            "case": path.stem,
            "shape": list(shape),
            "positive_slices": int(len(positive)),
            "displayed_slice": z,
            "processed_ct_sha256": digest,
            "arrays_pass": True
        })
        print(f"{path.stem}: arrays passed | {shape}", flush=True)

out = root / "Results/QC"
out.mkdir(parents=True, exist_ok=True)
fig.suptitle(
    "Resized training-input verification - reference labels, not predictions",
    fontsize=12
)
fig.tight_layout(rect=[0, 0, 1, 0.98])
figure = out / "coronacases_all10_resized_qc.png"
fig.savefig(figure, dpi=150)
plt.close(fig)

(root / "Documentation/processed_array_qc.json").write_text(
    json.dumps(report, indent=2), encoding="utf-8"
)
print("\nAll ten array checks passed.")
print("No identical processed CT arrays found.")
print("This does not establish patient independence.")
print("Saved figure:", figure)
