"""Frozen CPU inference on prepared CoronaCases NPZ; no target-label input."""
import argparse
import csv
import hashlib
import json
import time
from datetime import datetime
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--input', required=True, type=Path)
    parser.add_argument('--seed', type=int, choices=[42, 43, 44], default=42)
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error('--threads must be positive')
    import numpy as np
    import torch
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from compact_unet_leaky import CompactUNet

    torch.set_num_threads(args.threads)
    root = args.root.resolve()
    source = args.input.resolve()
    methods = {'baseline': ['ct'], 'lung_context': ['ct', 'lung'],
               'lung_distance': ['ct', 'lung', 'distance']}
    # Access only these keys; target is intentionally never read.
    with np.load(source, allow_pickle=False) as data:
        arrays = {key: np.asarray(data[key], dtype=np.float32)
                  for key in ('ct', 'lung', 'distance')}
    shape = arrays['ct'].shape
    if len(shape) != 3 or shape[0] == 0 or shape[1:] != (128, 128):
        raise ValueError(f'Expected nonempty (slices,128,128), got {shape}')
    for key, array in arrays.items():
        if array.shape != shape or not np.isfinite(array).all():
            raise ValueError(f'Invalid shape or nonfinite data: {key}')
        if array.min() < 0 or array.max() > 1:
            raise ValueError(f'{key} outside expected [0,1]')
    if not np.isin(arrays['lung'], [0, 1]).all() or not arrays['lung'].any():
        raise ValueError('Expected nonempty binary lung input')
    manifest = root / 'checkpoint_manifest.csv'
    with manifest.open(encoding='utf-8-sig', newline='') as stream:
        records = list(csv.DictReader(stream))
    jobs = []
    # Verify every selected checkpoint before starting inference.
    for method, keys in methods.items():
        selected = [r for r in records if r['method'] == method and
                    int(r['seed']) == args.seed and
                    Path(r['relative_path'].replace('\\', '/')).name == 'best_model.pt']
        if len(selected) != 1:
            raise ValueError(f'Missing/ambiguous manifest entry: {method}')
        rec = selected[0]
        checkpoint_path = (root / rec['relative_path'].replace('\\', '/')).resolve()
        if not checkpoint_path.is_relative_to(root):
            raise ValueError('Checkpoint path outside project')
        digest = hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()
        if digest.lower() != rec['sha256'].lower():
            raise ValueError(f'Checkpoint hash mismatch: {method}')
        state = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
        if state['seed'] != args.seed or state['in_channels'] != len(keys):
            raise ValueError(f'Checkpoint metadata mismatch: {method}')
        jobs.append((method, keys, state, digest))
    out = root / 'Results' / 'inference' / (source.stem + '_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir(parents=True, exist_ok=False)
    predictions = {}
    summaries = []
    for method, keys, state, digest in jobs:
        model = CompactUNet(in_channels=len(keys), base=state['base'])
        model.load_state_dict(state['model_state_dict'], strict=True)
        model.eval()
        probability = np.empty(shape, dtype=np.float32)
        start = time.perf_counter()
        with torch.inference_mode():
            for first in range(0, shape[0], 8):
                x = np.stack([arrays[key][first:first+8] for key in keys], axis=1)
                x = torch.from_numpy(np.ascontiguousarray(x))
                p = torch.sigmoid(model(x))[:, 0].numpy()
                if not np.isfinite(p).all():
                    raise RuntimeError('Nonfinite prediction')
                probability[first:first+len(p)] = p
        elapsed = time.perf_counter() - start
        mask = probability >= 0.5
        np.savez_compressed(out / f'{method}.npz', probability=probability,
                            prediction=mask.astype(np.uint8))
        predictions[method] = mask
        summary = {'method': method, 'seed': args.seed,
                   'checkpoint_epoch': int(state['epoch']), 'checkpoint_sha256': digest,
                   'predicted_grid_voxels': int(mask.sum()),
                   'predicted_grid_voxels_outside_supplied_lung': int((mask & (arrays['lung'] == 0)).sum()),
                   'forward_pass_seconds': elapsed}
        summaries.append(summary)
        print(json.dumps(summary), flush=True)
    # Same slices for every method, chosen without any infection reference labels.
    lung_slices = np.flatnonzero(arrays['lung'].sum(axis=(1, 2)) > 0)
    selected = [int(lung_slices[min(int(q*(len(lung_slices)-1)), len(lung_slices)-1)])
                for q in (0.25, 0.5, 0.75)]
    fig, axes = plt.subplots(3, 4, figsize=(12, 9), squeeze=False)
    for row, z in enumerate(selected):
        axes[row, 0].imshow(arrays['ct'][z], cmap='gray', vmin=0, vmax=1)
        axes[row, 0].set_title(f'CT | slice {z}')
        for col, method in enumerate(methods, 1):
            axes[row, col].imshow(arrays['ct'][z], cmap='gray', vmin=0, vmax=1)
            overlay = np.ma.masked_where(~predictions[method][z], predictions[method][z])
            axes[row, col].imshow(overlay, cmap='autumn', vmin=0, vmax=1, alpha=0.5)
            axes[row, col].set_title(method)
        for axis in axes[row]:
            axis.axis('off')
    fig.suptitle('Actual model inference | COVID supporting experiment\nReference lung inputs required; no infection reference labels used')
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out / 'prediction_overlays.png', dpi=160)
    plt.close(fig)
    report = {'input': str(source), 'input_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
              'shape': list(shape), 'threshold': 0.5, 'threads': args.threads,
              'torch_version': torch.__version__, 'target_labels_accessed': False,
              'selected_slices': selected, 'slice_selection': '25/50/75% of lung-containing slices',
              'scope': 'COVID supporting experiment, not hemorrhage validation',
              'limitations': ['Prepared 128x128 arrays only; not raw CT input',
                             'Supplied lung masks required', 'Voxel counts are resized-grid counts, not physical volumes',
                             'Forward timing excludes loading, plotting and serialization; not a benchmark',
                             'No ground-truth accuracy computed; no test-time tuning'],
              'models': summaries}
    (out / 'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print('INFERENCE FINISHED:', out)

if __name__ == '__main__':
    main()
