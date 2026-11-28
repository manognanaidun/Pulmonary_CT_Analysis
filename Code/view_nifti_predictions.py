import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, CheckButtons, Button
import nibabel as nib
import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=["007", "008"], default="008")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    case = f"coronacases_{args.case}"
    expected_ct = (
        root / "archive/ct_scans" / f"coronacases_org_{args.case}.nii"
    ).resolve()

    matches = []
    for folder in (root / "Results").glob("nifti_inference_*"):
        report_path = folder / "report.json"
        metrics_path = folder / "source_grid_evaluation/metrics.json"
        if not report_path.is_file() or not metrics_path.is_file():
            continue
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if (
            Path(report["ct"]).resolve() == expected_ct
            and report.get("seed") == 42
            and report.get("export_geometry_and_data_verified") is True
        ):
            matches.append((folder, report))

    if not matches:
        raise RuntimeError(f"No evaluated NIfTI prediction found for {case}")
    folder, report = sorted(matches, key=lambda item: item[0].name)[-1]
    metrics = json.loads(
        (folder / "source_grid_evaluation/metrics.json").read_text(
            encoding="utf-8"
        )
    )

    prediction_path = folder / "prediction_source_grid.nii.gz"
    reference_path = root / "archive/infection_mask" / f"{case}.nii"
    for path, expected_hash in (
        (expected_ct, report["ct_sha256"]),
        (prediction_path, metrics["prediction_sha256"]),
        (reference_path, metrics["reference_sha256"]),
    ):
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected_hash:
            raise RuntimeError(f"File changed since evaluation: {path}")

    images = [
        nib.load(expected_ct),
        nib.load(prediction_path),
        nib.load(reference_path),
    ]
    for image in images[1:]:
        if image.shape != images[0].shape or not np.allclose(
            image.affine, images[0].affine, atol=1e-4, rtol=0
        ):
            raise RuntimeError("Viewer input grids differ")

    print("Loading viewer arrays...", flush=True)
    ct = images[0].get_fdata(dtype=np.float32)
    prediction = np.asarray(images[1].dataobj) > 0
    reference = np.asarray(images[2].dataobj) > 0
    depth = ct.shape[2]
    initial = depth // 2

    fig, axes = plt.subplots(1, 2, figsize=(12, 7))
    fig.subplots_adjust(bottom=0.31, top=0.84)
    fig.suptitle(
        f"{case} | saved model predictions | CT + supplied lung | seed 42\n"
        f"Whole-case source-grid Dice: {metrics['source_grid']['dice']:.4f}"
    )
    fig.text(
        0.5, 0.04,
        "COVID supporting experiment. Supplied lung mask used. "
        "Array-plane display; not standardized radiological orientation.\n"
        "Prediction: yellow. Reference annotation: cyan. "
        "Scroll or use arrow keys to navigate. Close window to return to PowerShell.",
        ha="center", fontsize=9,
    )

    left = axes[0].imshow(
        ct[:, :, initial].T, cmap="gray", vmin=-1000, vmax=400
    )
    right = axes[1].imshow(
        ct[:, :, initial].T, cmap="gray", vmin=-1000, vmax=400
    )
    shape = ct[:, :, initial].T.shape
    pred_artist = axes[1].imshow(np.zeros((*shape, 4), dtype=np.float32))
    ref_artist = axes[1].imshow(np.zeros((*shape, 4), dtype=np.float32))
    for axis in axes:
        axis.axis("off")

    slice_slider = Slider(
        fig.add_axes([0.16, 0.22, 0.65, 0.035]),
        "Slice", 0, depth - 1, valinit=initial, valstep=1
    )
    opacity_slider = Slider(
        fig.add_axes([0.16, 0.16, 0.65, 0.035]),
        "Opacity", 0, 1, valinit=0.45
    )
    toggles = CheckButtons(
        fig.add_axes([0.82, 0.13, 0.16, 0.13]),
        ["Prediction", "Reference"], [True, False]
    )
    snapshot = Button(
        fig.add_axes([0.35, 0.085, 0.25, 0.045]), "Save current view"
    )

    def redraw(_=None):
        z = int(slice_slider.val)
        alpha = float(opacity_slider.val)
        show_pred, show_ref = toggles.get_status()
        plane = ct[:, :, z].T
        left.set_data(plane)
        right.set_data(plane)

        p = np.zeros((*plane.shape, 4), dtype=np.float32)
        r = np.zeros_like(p)
        if show_pred:
            p[prediction[:, :, z].T] = [1, 0.85, 0, alpha]
        if show_ref:
            r[reference[:, :, z].T] = [0, 1, 1, alpha]
        pred_artist.set_data(p)
        ref_artist.set_data(r)
        axes[0].set_title(f"CT | source slice index {z}")
        axes[1].set_title("Saved prediction / optional reference")
        fig.canvas.draw_idle()

    def move(amount):
        z = int(slice_slider.val)
        slice_slider.set_val(int(np.clip(z + amount, 0, depth - 1)))

    def key(event):
        if event.key in ("right", "up"):
            move(1)
        elif event.key in ("left", "down"):
            move(-1)

    def scroll(event):
        if event.inaxes in axes:
            move(1 if event.button == "up" else -1)

    def save(_):
        out = folder / "viewer_snapshots"
        out.mkdir(exist_ok=True)
        from datetime import datetime
        path = out / (
            f"slice_{int(slice_slider.val):03d}_"
            + datetime.now().strftime("%Y%m%d_%H%M%S_%f") + ".png"
        )
        fig.savefig(path, dpi=160)
        print("Saved:", path, flush=True)

    slice_slider.on_changed(redraw)
    opacity_slider.on_changed(redraw)
    toggles.on_clicked(redraw)
    snapshot.on_clicked(save)
    fig.canvas.mpl_connect("key_press_event", key)
    fig.canvas.mpl_connect("scroll_event", scroll)
    redraw()
    print("Viewer ready. Close its window when finished.", flush=True)
    plt.show()


if __name__ == "__main__":
    main()
