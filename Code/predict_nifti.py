import argparse
import csv
import hashlib
import json
from datetime import datetime
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from torch.nn.functional import interpolate

from compact_unet_leaky import CompactUNet


def resize_input(volume, nearest=False):
    tensor = torch.from_numpy(
        np.ascontiguousarray(volume.transpose(2, 1, 0), dtype=np.float32)
    )[:, None]
    options = {} if nearest else {"align_corners": False}
    return interpolate(
        tensor, size=(128, 128),
        mode="nearest" if nearest else "bilinear", **options
    )[:, 0].numpy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ct", type=Path, required=True)
    parser.add_argument("--lung", type=Path, required=True)
    parser.add_argument("--verify-prepared", type=Path)
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    torch.set_num_threads(4)

    ct_image = nib.load(args.ct)
    lung_image = nib.load(args.lung)

    if len(ct_image.shape) != 3:
        raise ValueError("Expected a 3D CT volume")
    if ct_image.shape != lung_image.shape or not np.allclose(
        ct_image.affine, lung_image.affine, atol=1e-4, rtol=0
    ):
        raise ValueError("CT and lung mask grids do not match")

    matrix = ct_image.affine[:3, :3]
    spacing = np.linalg.norm(matrix, axis=0)
    if (
        not np.isfinite(ct_image.affine).all()
        or np.any(spacing <= 0)
        or not np.allclose(
            (matrix / spacing).T @ (matrix / spacing),
            np.eye(3), atol=1e-4
        )
    ):
        raise ValueError("Invalid or sheared spatial grid")

    ct = ct_image.get_fdata(dtype=np.float32)
    raw_lung = lung_image.get_fdata(dtype=np.float32)
    if not np.isfinite(ct).all() or not np.isfinite(raw_lung).all():
        raise ValueError("Nonfinite input values")
    if not np.isin(raw_lung, [0, 1, 2]).all():
        raise ValueError("Expected lung mask labels 0/1 or 0/1/2")
    lung = raw_lung > 0
    del raw_lung
    if not lung.any():
        raise ValueError("Empty lung mask")

    # Preserve the original training preprocessing exactly.
    ct128 = resize_input((np.clip(ct, -1000, 400) + 1000) / 1400)
    lung128 = (resize_input(lung, nearest=True) > 0.5).astype(np.float32)
    del ct, lung

    verified = False
    if args.verify_prepared:
        with np.load(args.verify_prepared, allow_pickle=False) as saved:
            if (
                tuple(saved["original_shape"]) != ct_image.shape
                or not np.allclose(
                    saved["original_affine"], ct_image.affine,
                    atol=1e-4, rtol=0
                )
                or saved["ct"].shape != ct128.shape
                or saved["lung"].shape != lung128.shape
            ):
                raise ValueError("Prepared reference geometry differs")
            if not np.allclose(
                ct128, saved["ct"], atol=1e-6, rtol=0
            ):
                raise ValueError("CT preprocessing does not reproduce reference")
            if not np.array_equal(lung128, saved["lung"]):
                raise ValueError("Lung preprocessing does not reproduce reference")
        verified = True
        print("Original-volume preprocessing reproduced prepared inputs.", flush=True)

    with (root / "checkpoint_manifest.csv").open(
        encoding="utf-8-sig", newline=""
    ) as f:
        records = [
            r for r in csv.DictReader(f)
            if r["method"] == "lung_context" and int(r["seed"]) == 42
            and r["relative_path"].replace("\\", "/").endswith(
                "/best_model.pt"
            )
        ]
    if len(records) != 1:
        raise ValueError("Missing/ambiguous checkpoint")
    checkpoint_path = root / records[0]["relative_path"].replace("\\", "/")
    digest = hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()
    if digest.lower() != records[0]["sha256"].lower():
        raise ValueError("Checkpoint hash mismatch")

    state = torch.load(
        checkpoint_path, map_location="cpu", weights_only=True
    )
    if state["in_channels"] != 2 or state["seed"] != 42:
        raise ValueError("Unexpected checkpoint metadata")
    model = CompactUNet(in_channels=2, base=state["base"])
    model.load_state_dict(state["model_state_dict"], strict=True)
    model.eval()

    probability128 = np.empty_like(ct128)
    with torch.inference_mode():
        for start in range(0, len(ct128), 8):
            batch = np.stack(
                [ct128[start:start+8], lung128[start:start+8]], axis=1
            )
            result = torch.sigmoid(model(torch.from_numpy(
                np.ascontiguousarray(batch, dtype=np.float32)
            )))[:, 0].numpy()
            if not np.isfinite(result).all():
                raise RuntimeError("Nonfinite prediction")
            probability128[start:start+len(result)] = result

    out = root / "Results" / (
        "nifti_inference_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    )
    out.mkdir(parents=True, exist_ok=False)

    np.savez_compressed(
        out / "prediction_model_grid.npz",
        probability=probability128,
        prediction=(probability128 >= 0.5).astype(np.uint8),
    )

    # Restore probabilities in-plane, preserving original slice order.
    # Threshold AFTER interpolation on the source grid.
    source_probability = np.empty(ct_image.shape, dtype=np.float32)
    for start in range(0, len(probability128), 8):
        tensor = torch.from_numpy(
            np.ascontiguousarray(probability128[start:start+8])
        )[:, None]
        restored = interpolate(
            tensor,
            size=(ct_image.shape[1], ct_image.shape[0]),
            mode="bilinear", align_corners=False,
        )[:, 0].numpy()
        source_probability[:, :, start:start+len(restored)] = (
            restored.transpose(2, 1, 0)
        )

    source_mask = (source_probability >= 0.5).astype(np.uint8)

    for name, array in (
        ("probability_source_grid.nii.gz", source_probability),
        ("prediction_source_grid.nii.gz", source_mask),
    ):
        header = ct_image.header.copy()
        header.set_data_dtype(array.dtype)
        header.set_intent("none")
        header["cal_min"] = 0
        header["cal_max"] = 1
        header["descrip"] = b"COVID supporting model prediction; not trauma validation"
        output = nib.Nifti1Image(array, ct_image.affine, header=header)
        # Make output scaling explicit, rather than inheriting CT scaling.
        output.header.set_slope_inter(1, 0)
        path = out / name
        nib.save(output, path)

        # Verify saved geometry and data.
        reloaded = nib.load(path)
        if (
            reloaded.shape != ct_image.shape
            or not np.allclose(
                reloaded.affine, ct_image.affine, atol=1e-4, rtol=0
            )
            or not np.array_equal(
                np.asarray(reloaded.dataobj), array
            )
        ):
            raise RuntimeError(f"Saved NIfTI verification failed: {name}")

    report = {
        "ct": str(args.ct.resolve()),
        "lung": str(args.lung.resolve()),
        "ct_sha256": hashlib.sha256(args.ct.read_bytes()).hexdigest(),
        "lung_sha256": hashlib.sha256(args.lung.read_bytes()).hexdigest(),
        "checkpoint_sha256": digest,
        "method": "CT + supplied lung mask",
        "seed": 42,
        "source_shape": list(ct_image.shape),
        "source_axis_codes": list(nib.aff2axcodes(ct_image.affine)),
        "source_spatial_unit": ct_image.header.get_xyzt_units()[0],
        "prepared_inputs_verified": verified,
        "threshold": 0.5,
        "source_grid_predicted_voxels": int(source_mask.sum()),
        "export_geometry_and_data_verified": True,
        "physical_volume_ml": None,
        "restoration": "Bilinear probability upsampling, then threshold",
        "limitations": [
            "Input intensity units and acquisition eligibility require verification",
            "Supplied lung mask required; not fully automatic",
            "No orientation canonicalization; arbitrary acquisition orientations "
            "are not validated",
            "Source-grid export does not recover detail lost at 128x128",
            "Source-grid masks differ from resizing thresholded model-grid masks",
            "No infection labels read; no accuracy metrics calculated",
            "No physical volume reported until units are verified",
            "COVID supporting experiment, not traumatic hemorrhage validation",
        ],
    }
    (out / "report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2), flush=True)
    print("\nNIFTI INFERENCE FINISHED:", out)


if __name__ == "__main__":
    main()
