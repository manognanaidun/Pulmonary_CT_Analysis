"""Fixed model-seeded opacity refinement, evaluated on development examples.

No training, threshold search, synthetic-mask-guided inference or physical volumes.
"""
import argparse
import csv
import hashlib
import json
import shutil
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

SETTINGS = dict(seed_probability=.5, growth_probability=.15,
                minimum_hu=-750., maximum_hu=50.,
                max_distance_model_voxels=2., max_seed_hu_difference=200.,
                connectivity=6)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def refine(ct_normalized, lung, probability):
    """Inputs contain no labels or insertion location. Return binary mask.

    Retain original predictions. Add only six-connected candidate voxels within
    two model-grid voxels of original eligible seeds, with lower probability
    and local intensity constraints. Distances are NOT millimetres.
    """
    require(ct_normalized.ndim == 3 and ct_normalized.shape == lung.shape == probability.shape,
            'CT, lung and probability grids differ.')
    require(np.isfinite(ct_normalized).all() and np.isfinite(probability).all(), 'Nonfinite input.')
    require(ct_normalized.min() >= -1e-5 and ct_normalized.max() <= 1.00001,
            'Expected normalized CT in [0,1].')
    require(probability.min() >= 0 and probability.max() <= 1, 'Invalid probabilities.')
    hu = ct_normalized * 1400. - 1000.
    baseline = probability >= SETTINGS['seed_probability']
    eligible_intensity = (hu >= SETTINGS['minimum_hu']) & (hu <= SETTINGS['maximum_hu'])
    seeds = baseline & lung & eligible_intensity
    if not seeds.any():
        return baseline.copy(), dict(seed_voxels=0, added_voxels=0)
    distance, nearest = ndi.distance_transform_edt(~seeds, return_indices=True)
    nearest_hu = hu[tuple(nearest)]
    candidate = lung & eligible_intensity
    candidate &= probability >= SETTINGS['growth_probability']
    candidate &= distance <= SETTINGS['max_distance_model_voxels']
    candidate &= np.abs(hu - nearest_hu) <= SETTINGS['max_seed_hu_difference']
    grown = ndi.binary_propagation(seeds, structure=ndi.generate_binary_structure(3, 1),
                                   mask=candidate | seeds)
    result = baseline | grown
    require(not (baseline & ~result).any(), 'Original predictions unexpectedly removed.')
    require(not ((result & ~baseline) & ~lung).any(), 'Growth outside lung.')
    return result, dict(seed_voxels=int(seeds.sum()), added_voxels=int((result & ~baseline).sum()))


def metrics(pred, target):
    tp = int((pred & target).sum()); fp = int((pred & ~target).sum()); fn = int((~pred & target).sum())
    denom = 2 * tp + fp + fn
    return dict(dice=2*tp/denom if denom else 1.,
                iou=tp/(tp+fp+fn) if tp+fp+fn else 1.,
                precision=tp/(tp+fp) if tp+fp else None,
                recall=tp/(tp+fn) if tp+fn else None,
                tp=tp, fp=fp, fn=fn, predicted_voxels=int(pred.sum()), reference_voxels=int(target.sum()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--run', type=Path, required=True, help='Completed synthetic adaptation run directory.')
    args = parser.parse_args()
    root, run = args.root.resolve(), args.run.resolve()
    config = json.loads((run/'config.json').read_text(encoding='utf-8-sig'))
    previous_summary = json.loads((run/'summary.json').read_text(encoding='utf-8-sig'))
    split = json.loads((root/'Experiments/coronacases_development_split.json').read_text(encoding='utf-8-sig'))
    cases = config['validation']
    require(set(cases) == set(split['validation']), 'Development split changed.')
    require(not set(cases) & set(split['train'] + split['reserved']), 'Overlapping patient IDs.')
    require(set(config['train']) == set(split['train']), 'Training split changed.')
    require(config['threshold'] == .5, 'Expected original fixed threshold 0.5.')
    out = run/'Refinement'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True, exist_ok=False)
    shutil.copy2(__file__, out/'refinement_script_used.py')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows, counts, input_hashes = [], [], {}
    for case in cases:
        print('Refining:', case, flush=True)
        prepared = root/'Processed_Data/CoronaCases128'/f'{case}.npz'
        expected = config.get('prepared_file_sha256', {}).get(case)
        require(expected is not None and sha(prepared) == expected, 'Prepared-data provenance mismatch.')
        reference = run/f'{case}_synthetic_reference.npz'
        probabilities = run/f'{case}_latest_predictions.npz'
        input_hashes[case] = {str(p): sha(p) for p in (prepared, reference, probabilities)}
        with np.load(prepared, allow_pickle=False) as f:
            ct = f['ct'].astype(np.float32)
            lung = f['lung'] > 0
        with np.load(reference, allow_pickle=False) as f:
            synthetic = f['ct'].astype(np.float32)
        with np.load(probabilities, allow_pickle=False) as f:
            p0 = f['original_probability'].astype(np.float32)
            p1 = f['synthetic_probability'].astype(np.float32)
        # Inference completed before accessing infection/insertion evaluation masks.
        refined0, stats0 = refine(ct, lung, p0)
        refined1, stats1 = refine(synthetic, lung, p1)
        baseline0, baseline1 = p0 >= .5, p1 >= .5
        with np.load(prepared, allow_pickle=False) as f:
            target = f['target'] > 0
        with np.load(reference, allow_pickle=False) as f:
            insertion = f['insertion'] > 0
            union = f['union_target'] > 0
        with np.load(probabilities, allow_pickle=False) as f:
            require(np.array_equal(insertion, f['insertion'] > 0), 'Insertion reference mismatch.')
        require(insertion.shape == ct.shape and not (insertion & target).any(), 'Invalid insertion reference.')
        require(np.array_equal(union, target | insertion), 'Union reference mismatch.')
        require(insertion.any(), 'Empty insertion.')
        for method, a, b in [('selected_3d_model', baseline0, baseline1),
                              ('selected_3d_plus_refinement', refined0, refined1)]:
            added = b & ~a
            m0, m1, mi = metrics(a, target), metrics(b, union), metrics(added, insertion)
            row = dict(case=case, method=method,
                       original_infection_dice=m0['dice'], synthetic_union_dice=m1['dice'],
                       original_infection_precision=m0['precision'], original_infection_recall=m0['recall'],
                       synthetic_union_precision=m1['precision'], synthetic_union_recall=m1['recall'],
                       added_vs_insertion_dice=mi['dice'],
                       insertion_coverage=float((b & insertion).sum()/insertion.sum()),
                       original_insertion_coverage=float((a & insertion).sum()/insertion.sum()),
                       added_predictions_outside_insertion=int((added & ~insertion).sum()),
                       inserted_voxels=int(insertion.sum()),
                       predicted_insertion_voxels=int((b & insertion).sum()))
            rows.append(row)
            print(json.dumps(row, indent=2), flush=True)
        counts.append(dict(case=case, original=stats0, synthetic=stats1))
        np.savez_compressed(out/f'{case}_refined_masks.npz', original=refined0.astype(np.uint8),
                            synthetic=refined1.astype(np.uint8), insertion=insertion.astype(np.uint8))
        # Three predetermined depth quantiles of insertion support, not best-score slices.
        zs = np.flatnonzero(insertion.any(axis=(1, 2)))
        selected_z = [int(zs[int(round(q*(len(zs)-1)))]) for q in (.25, .5, .75)]
        fig, axes = plt.subplots(3, 4, figsize=(13, 10), constrained_layout=True)
        for j, z in enumerate(selected_z):
            for k, (volume, title) in enumerate([(ct, 'Original COVID CT'), (synthetic, 'Synthetic + reference'),
                                                (synthetic, 'Selected 3D model'), (synthetic, '3D + fixed refinement')]):
                ax = axes[j, k]
                # Array rows are model-grid y; lower origin is a consistent display
                # convention, not an independently verified anatomical orientation.
                ax.imshow(volume[z], cmap='gray', vmin=0, vmax=1, origin='lower')
                if k > 0:
                    ax.contour(insertion[z], levels=[.5], colors=['cyan'], linewidths=.8, origin='lower')
                if k in (2, 3):
                    pred = (baseline1 if k == 2 else refined1)[z]
                    ax.imshow(np.ma.masked_where(~pred, pred), origin='lower',
                              cmap='Reds', vmin=0, vmax=1, alpha=.45)
                ax.set_title(f'{title}\nz index {z}', fontsize=9)
                ax.axis('off')
        fig.suptitle(f'{case}: SYNTHETIC DEVELOPMENT EXPERIMENT\nCyan: inserted support; red: all predicted lesions. Model grid; no physical volume claim.', fontsize=11)
        fig.savefig(out/f'{case}_refinement_comparison.png', dpi=180)
        plt.close(fig)
    with (out/'refinement_metrics.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    summary = dict(scope='Synthetic opacity development comparison; not real hemorrhage validation',
                   selected_model_epoch=previous_summary['selected_epoch'], settings=SETTINGS,
                   normalization_assumption='Prepared CT = (clip(HU,-1000,400)+1000)/1400',
                   source_run=str(run), source_run_config_sha256=sha(run/'config.json'),
                   script_sha256=sha(Path(__file__)), input_hashes=input_hashes,
                   validation_cases=cases, reserved_files_opened=False,
                   parameter_search_performed=False, inference_used_reference_lesion_masks=False,
                   growth_counts=counts, metrics=rows,
                   limitations=['Development cases already inspected; no independent performance claim.',
                                'Limits are in model-grid voxels, not millimetres.',
                                'Intensity conversion relies on original preprocessing convention.',
                                'Nearest-seed similarity can still leak into vessels or infection.',
                                'All baseline predictions are retained; original false positives are not removed.',
                                'Added-prediction Dice is a response diagnostic, not total-lesion segmentation Dice.',
                                'Existing lung mask is a supplied reference anatomy input.',
                                'Display uses array coordinates; anatomical orientation not independently verified.'])
    (out/'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print('REFINEMENT COMPLETE:', out, flush=True)


if __name__ == '__main__':
    main()
