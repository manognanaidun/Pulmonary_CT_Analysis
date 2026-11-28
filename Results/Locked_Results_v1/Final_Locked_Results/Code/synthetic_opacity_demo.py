"""Controlled synthetic lung-opacity insertion. Not a clinical hemorrhage simulator."""
import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import nibabel as nib
from scipy import ndimage as ndi


def generate(ct, lung, infection, spacing, seed):
    """Return modified CT and opacity weights; never edit inputs in place."""
    rng = np.random.default_rng(seed)
    # Radiologist infection annotations are incomplete descriptions of pathology.
    # These are eligible aerated voxels, not certified healthy tissue.
    d_lung = ndi.distance_transform_edt(lung, sampling=spacing)
    d_infection = (ndi.distance_transform_edt(~infection, sampling=spacing)
                   if infection.any() else np.full(ct.shape, np.inf))
    allowed = lung & (d_lung >= 2) & (d_infection > 5)
    allowed &= np.isfinite(ct) & (ct >= -950) & (ct <= -550)
    candidates = np.flatnonzero(allowed & (d_lung >= 6) & (d_lung <= 22))
    if not candidates.size:
        raise ValueError('No suitable aerated region found. Try another case; do not relax checks blindly.')
    voxel_ml = float(np.prod(spacing) / 1000)
    for _ in range(100):
        center = np.array(np.unravel_index(rng.choice(candidates), ct.shape))
        radii = rng.uniform(10, 19, size=3)  # mm; arbitrary experimental settings
        extent = np.ceil(1.4 * radii / spacing).astype(int)
        lo = np.maximum(center - extent, 0)
        hi = np.minimum(center + extent + 1, ct.shape)
        box = tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))
        coords = np.ogrid[tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))]
        radius2 = sum(((g - c) * s / r) ** 2
                      for g, c, s, r in zip(coords, center, spacing, radii))
        shape = tuple((hi - lo).tolist())
        noise = ndi.gaussian_filter(rng.normal(size=shape), sigma=np.maximum(3 / spacing, .5))
        noise /= max(float(noise.std()), 1e-6)
        core = (radius2 < 1 + .13 * np.clip(noise, -2, 2)) & allowed[box]
        components, n = ndi.label(core)
        if not n:
            continue
        counts = np.bincount(components.ravel())
        counts[0] = 0
        core = components == counts.argmax()
        if core.sum() * voxel_ml < 2:
            continue
        feather = ndi.gaussian_filter(core.astype(np.float32), sigma=np.maximum(1.2 / spacing, .5))
        feather *= allowed[box]
        feather[feather < .05] = 0
        if feather.max() < .5:
            continue
        texture = ndi.gaussian_filter(rng.normal(size=shape), sigma=np.maximum(1 / spacing, .5))
        texture /= max(float(texture.std()), 1e-6)
        # Blend toward denser opacity; these HU targets are experiment parameters,
        # not a diagnostic threshold or clinically validated generative model.
        target = np.clip(-380 + 35 * texture, -480, -280)
        weights = .8 * feather
        modified = ct.copy()
        modified[box] = ct[box] * (1 - weights) + target * weights
        alpha = np.zeros(ct.shape, dtype=np.float32)
        alpha[box] = weights
        return modified, alpha, center.tolist()
    raise ValueError('Could not place a sufficiently large connected opacity. Try another case.')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--case', default='001', choices=[f'{i:03d}' for i in range(1, 11)])
    p.add_argument('--seed', type=int, default=20261127)
    p.add_argument('--assume-mm', action='store_true', help='Explicitly assume mm if NIfTI spatial units are unknown.')
    args = p.parse_args()
    base = args.root / 'archive'
    paths = {
        'ct': base / 'ct_scans' / f'coronacases_org_{args.case}.nii',
        'lung': base / 'lung_mask' / f'coronacases_{args.case}.nii',
        'infection': base / 'infection_mask' / f'coronacases_{args.case}.nii',
    }
    for key, path in paths.items():
        if not path.exists() and Path(str(path) + '.gz').exists():
            paths[key] = Path(str(path) + '.gz')
    imgs = {key: nib.load(str(path)) for key, path in paths.items()}
    ref = imgs['ct']
    if len(ref.shape) != 3:
        raise ValueError('CT must be a 3D volume.')
    for key, img in imgs.items():
        if img.shape != ref.shape or not np.allclose(img.affine, ref.affine, atol=1e-4):
            raise ValueError(f'{key}: shape or affine does not match CT. Stop and inspect registration.')
    units = ref.header.get_xyzt_units()[0]
    scale = {'mm': 1., 'meter': 1000., 'micron': .001}.get(units)
    if scale is None:
        if not args.assume_mm:
            raise ValueError('Spatial units unknown. Verify source metadata; rerun with --assume-mm only if spacing is in mm.')
        scale = 1.
    matrix = ref.affine[:3, :3] * scale
    spacing = np.linalg.norm(matrix, axis=0)
    if np.any(spacing <= 0) or not np.allclose((matrix / spacing).T @ (matrix / spacing), np.eye(3), atol=1e-4):
        raise ValueError('Unsupported affine: invalid spacing or shear.')
    ct = ref.get_fdata(dtype=np.float32)
    if not np.isfinite(ct).all():
        raise ValueError('CT contains non-finite values.')
    lung_data = imgs['lung'].get_fdata(dtype=np.float32)
    infection_data = imgs['infection'].get_fdata(dtype=np.float32)
    if not np.isfinite(lung_data).all() or not np.isfinite(infection_data).all():
        raise ValueError('Masks contain non-finite values.')
    if lung_data.min() < 0 or infection_data.min() < 0:
        raise ValueError('Unexpected negative mask labels.')
    lung, infection = lung_data > 0, infection_data > 0
    if not lung.any():
        raise ValueError('Empty lung mask.')
    q = np.percentile(ct[lung], [1, 50, 99])
    print('Lung intensity percentiles (1,50,99):', q)
    if q[0] > -600 or q[1] < -1100 or q[2] > 4000:
        raise ValueError('Unexpected intensity scale: input must contain original HU, not 0-255 images.')
    modified, alpha, center = generate(ct, lung, infection, spacing, args.seed)
    mask = modified != ct  # exact support of saved float32 changes
    if not mask.any() or np.any(mask & infection) or np.any(mask & ~lung):
        raise ValueError('Synthetic insertion checks failed.')
    out = args.root / 'Synthetic_Experiments' / (
        f'coronacases_{args.case}_seed{args.seed}_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir(parents=True, exist_ok=False)
    def save(name, data, dtype):
        header = ref.header.copy()
        header.set_data_dtype(dtype)
        header.set_slope_inter(1, 0)
        image = nib.Nifti1Image(data.astype(dtype), ref.affine, header)
        image.header.set_slope_inter(1, 0)
        nib.save(image, str(out / name))
    save('synthetic_ct.nii.gz', modified, np.float32)
    save('insertion_mask.nii.gz', mask, np.uint8)
    save('blending_weights.nii.gz', alpha, np.float32)
    voxel_ml = float(abs(np.linalg.det(matrix)) / 1000)
    summary = {
        'label': 'SYNTHETIC LUNG OPACITY - PROOF OF CONCEPT; NOT REAL HEMORRHAGE',
        'case': args.case, 'seed': args.seed, 'inputs': {k: str(v) for k, v in paths.items()},
        'shape': list(ct.shape), 'spacing_mm': spacing.tolist(), 'source_spatial_units': units,
        'assumed_mm': units not in ('mm', 'meter', 'micron'),
        'center_voxel': center, 'inserted_voxels': int(mask.sum()),
        'inserted_support_volume_ml': float(mask.sum() * voxel_ml),
        'inserted_support_percent_of_reference_lung': float(100 * mask.sum() / lung.sum()),
        'mask_definition': 'Exact voxels changed in float32 synthetic CT, including feathered boundary.',
        'existing_infection_overlap_voxels': int((mask & infection).sum()),
        'parameters': {'eligible_HU': [-950, -550], 'infection_margin_mm': 5,
                       'lung_interior_margin_mm': 2, 'ellipsoid_radius_range_mm': [10, 19],
                       'target_HU_mean': -380, 'target_HU_sd': 35,
                       'maximum_blend_fraction': .8},
        'limitations': ['Not clinically validated or a diagnosis.',
                       'Base CT contains COVID infection; no certified healthy controls.',
                       'No model predictions or accuracy metrics generated by this script.',
                       'Treat patient, not synthetic variant or slice, as the split unit.',
                       'Insertion support volume is an experimental definition, not clinical hemorrhage volume.'],
    }
    (out / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    # Canonical reorientation is used only for display, never by altering output geometry.
    displays = [nib.as_closest_canonical(nib.Nifti1Image(x.astype(np.float32), ref.affine)).get_fdata()
                for x in (ct, modified, mask, infection)]
    orig, syn, support, old = displays
    z = int(np.argmax(support.sum(axis=(0, 1))))
    fig, axes = plt.subplots(1, 3, figsize=(14, 5), constrained_layout=True)
    aspect = nib.affines.voxel_sizes(nib.as_closest_canonical(ref).affine)[1] / nib.affines.voxel_sizes(nib.as_closest_canonical(ref).affine)[0]
    for ax, data, title in zip(axes, (orig, syn, syn),
                               ('Original CT (COVID source)', 'Synthetic opacity inserted', 'Known insertion support (red)')):
        ax.imshow(data[:, :, z].T, cmap='gray', origin='lower', vmin=-1000, vmax=200, aspect=aspect)
        ax.set_title(title)
        ax.axis('off')
    axes[2].imshow(np.ma.masked_where(support[:, :, z].T == 0, support[:, :, z].T),
                   cmap='Reds', vmin=0, vmax=1, origin='lower', alpha=.5, aspect=aspect)
    fig.suptitle('SYNTHETIC LUNG OPACITY - PROOF OF CONCEPT\nKnown insertion support: '
                 f'{summary["inserted_support_volume_ml"]:.2f} mL; not a model prediction')
    fig.savefig(out / 'synthetic_comparison.png', dpi=180)
    plt.close(fig)
    print(json.dumps(summary, indent=2))
    print('\nSAVED:', out)


if __name__ == '__main__':
    main()
