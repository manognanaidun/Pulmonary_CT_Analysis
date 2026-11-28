"""Separate model-grid synthetic-opacity adaptation of an existing CompactSwin3D.

No diagnostic hemorrhage claims. No source-grid volume claims. Reserved cases
are never opened. Validation is development data, not independent evidence.
"""
import argparse
import csv
import hashlib
import json
import random
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

PATCH = (32, 64, 64)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def metric(pred, target):
    pred, target = pred.astype(bool), target.astype(bool)
    tp = int((pred & target).sum())
    fp = int((pred & ~target).sum())
    fn = int((~pred & target).sum())
    d = 2 * tp + fp + fn
    return dict(dice=2 * tp / d if d else 1.,
                iou=tp / (tp + fp + fn) if tp + fp + fn else 1.,
                precision=tp / (tp + fp) if tp + fp else None,
                recall=tp / (tp + fn) if tp + fn else None,
                tp=tp, fp=fp, fn=fn,
                predicted_voxels=int(pred.sum()), reference_voxels=int(target.sum()))


def insert(x, target, rng):
    """Insert arbitrary experimental opacity on normalized model grid.

    Radii and exclusions are voxel-based, not physical millimetres. The lung and
    distance input channels are unchanged. Exact changed support defines label.
    """
    eligible = (x[1] > .5) & ~ndi.binary_dilation(target > 0, iterations=2)
    eligible &= (x[0] >= 50 / 1400) & (x[0] <= 450 / 1400)
    eligible &= ndi.binary_erosion(x[1] > .5, iterations=1)
    points = np.flatnonzero(eligible)
    require(points.size > 0, 'No eligible aerated voxels outside infection.')
    for _ in range(60):
        center = np.array(np.unravel_index(rng.choice(points), target.shape))
        radii = np.array([rng.uniform(3, 7), rng.uniform(3, 9), rng.uniform(3, 9)])
        low = np.maximum(center - np.ceil(radii * 1.4).astype(int), 0)
        high = np.minimum(center + np.ceil(radii * 1.4).astype(int) + 1, target.shape)
        region = tuple(slice(int(a), int(b)) for a, b in zip(low, high))
        g = np.ogrid[tuple(slice(int(a), int(b)) for a, b in zip(low, high))]
        r2 = sum(((v - c) / r) ** 2 for v, c, r in zip(g, center, radii))
        noise = ndi.gaussian_filter(rng.normal(size=r2.shape), 1)
        noise /= max(float(noise.std()), 1e-6)
        core = (r2 < 1 + .15 * np.clip(noise, -2, 2)) & eligible[region]
        labels, n = ndi.label(core)
        if n == 0:
            continue
        sizes = np.bincount(labels.ravel()); sizes[0] = 0
        core = labels == sizes.argmax()
        if core.sum() < 50:
            continue
        alpha = ndi.gaussian_filter(core.astype(np.float32), .7) * eligible[region]
        alpha[alpha < .05] = 0
        alpha *= rng.uniform(.55, .95)
        hu = rng.uniform(-500, -180) + 25 * np.clip(noise, -2, 2)
        desired = (hu + 1000) / 1400
        modified = x.copy()
        modified[0][region] = x[0][region] * (1 - alpha) + desired * alpha
        mask = modified[0] != x[0]
        if mask.sum() >= 50:
            require(not (mask & (target > 0)).any(), 'Insertion overlaps existing infection.')
            require(not (mask & (x[1] <= .5)).any(), 'Insertion outside supplied lung.')
            return modified, mask
    raise ValueError('Unable to insert opacity. No parameters relaxed automatically.')


def load_case(path):
    with np.load(path, allow_pickle=False) as f:
        arrays = [f[k].astype(np.float32) for k in ('ct', 'lung', 'distance', 'target')]
    ct, lung, distance, target = arrays
    require(ct.ndim == 3 and all(a.shape == ct.shape for a in arrays), 'Unexpected prepared array shapes.')
    require(ct.shape[1:] == (128, 128), 'Expected existing 128x128 in-plane processed data.')
    require(all(np.isfinite(a).all() for a in arrays), 'Nonfinite input.')
    require(all(s >= p for s, p in zip(ct.shape, PATCH)), 'Volume too small for patches.')
    require(np.isin(lung, [0, 1]).all() and np.isin(target, [0, 1]).all(), 'Nonbinary labels.')
    require(ct.min() >= -1e-5 and ct.max() <= 1.00001, 'Expected preprocessed CT in [0,1].')
    require(distance.min() >= 0 and distance.max() <= 1.00001, 'Distance input not in [0,1].')
    return np.stack((ct, lung, distance)), target > 0


def starts(n, size):
    result = list(range(0, n - size + 1, size // 2))
    if result[-1] != n - size:
        result.append(n - size)
    return result


def infer(model, x, torch, device):
    model.eval()
    shape = x.shape[1:]
    grid = np.meshgrid(*[np.linspace(-1, 1, p) for p in PATCH], indexing='ij')
    weights = np.maximum(np.exp(-sum(g*g for g in grid) / (2 * .4**2)), .001).astype(np.float32)
    total = np.zeros(shape, np.float32)
    count = np.zeros(shape, np.float32)
    positions = [starts(s, p) for s, p in zip(shape, PATCH)]
    n = int(np.prod([len(v) for v in positions]))
    done = 0
    with torch.inference_mode():
        for z in positions[0]:
            for y in positions[1]:
                for a in positions[2]:
                    region = tuple(slice(v, v + p) for v, p in zip((z, y, a), PATCH))
                    tensor = torch.from_numpy(x[(slice(None),) + region].copy())[None].to(device)
                    prob = torch.sigmoid(model(tensor))[0, 0].cpu().numpy()
                    require(prob.shape == PATCH and np.isfinite(prob).all(), 'Invalid model prediction.')
                    total[region] += prob * weights
                    count[region] += weights
                    done += 1
                    if done % 50 == 0 or done == n:
                        print(f'  Inference patches {done}/{n}', flush=True)
    require((count > 0).all(), 'Incomplete inference coverage.')
    return total / count


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def plot_case(out, case, x, modified, insertion, before, after):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    z = int(insertion.sum(axis=(1, 2)).argmax())
    fig, axes = plt.subplots(1, 4, figsize=(14, 4), constrained_layout=True)
    for ax, data, title in zip(axes, (x[0], modified[0], modified[0], modified[0]),
                               ('Original COVID CT', 'Synthetic input + support', 'Frozen 3D baseline', 'Adapted 3D model')):
        ax.imshow(data[z], cmap='gray', vmin=0, vmax=1)
        ax.set_title(title); ax.axis('off')
    for ax in axes[1:]:
        ax.contour(insertion[z], levels=[.5], colors=['cyan'], linewidths=.8)
    for ax, pred in zip(axes[2:], (before, after)):
        ax.imshow(np.ma.masked_where(~pred[z], pred[z]), cmap='Reds', vmin=0, vmax=1, alpha=.45)
    fig.suptitle(f'{case}: synthetic development evaluation, 128-grid\nCyan: inserted support; red: ALL predicted lesions (includes infection); no physical volume claim')
    fig.savefig(out / f'{case}_comparison.png', dpi=200)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--checkpoint', type=Path)
    p.add_argument('--check-only', action='store_true')
    p.add_argument('--epochs', type=int, default=3)
    p.add_argument('--steps', type=int, default=60)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--seed', type=int, default=73)
    p.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    args = p.parse_args()
    require(args.epochs > 0 and args.steps > 0 and 0 < args.lr <= .01, 'Invalid training settings.')
    root = args.root.resolve()
    split_path = root / 'Experiments/coronacases_development_split.json'
    split = json.loads(split_path.read_text(encoding='utf-8-sig'))
    train, val, reserved = [split[k] for k in ('train', 'validation', 'reserved')]
    require(all(isinstance(ids, list) and len(ids) > 0 for ids in (train, val)), 'Empty split.')
    require(all(len(ids) == len(set(ids)) for ids in (train, val, reserved)), 'Duplicate split IDs.')
    require(not set(train) & set(val) and not set(train + val) & set(reserved), 'Patient overlap.')
    for case in train + val:
        require(case in [f'coronacases_{i:03d}' for i in range(1, 11)], 'Unexpected patient ID.')
    checkpoint_path = args.checkpoint or root / ('Experiments/'
        'swin3d_ssl_anatomy_seed42_20261126_212622_039642/best_model.pt')
    require(checkpoint_path.is_file(), 'Checkpoint not found. Supply --checkpoint with the correct best_model.pt.')
    sys.path.insert(0, str(root / 'Code'))
    import torch
    from compact_swin3d import CompactSwin3D
    torch.set_num_threads(4)
    require(args.device == 'cpu' or torch.cuda.is_available(), 'CUDA requested but unavailable.')
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = torch.device(args.device)
    state = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    cfg = state['config']
    require(set(cfg['train']) == set(train) and set(cfg['validation']) == set(val), 'Checkpoint split mismatch.')
    require(set(cfg['reserved']) == set(reserved), 'Checkpoint reserved split mismatch.')
    require(cfg.get('input_channels') == 3, 'Expected three-channel checkpoint.')
    require(tuple(cfg['patch_size']) == PATCH, 'Checkpoint patch size mismatch.')
    model = CompactSwin3D(in_channels=3, dim=16)
    model.load_state_dict(state['model_state_dict'], strict=True)
    model.to(device)
    # Check actual output shape without invoking any imported training scripts.
    model.eval()
    with torch.inference_mode():
        shape = tuple(model(torch.zeros((1, 3) + PATCH, device=device)).shape)
    require(shape == (1, 1) + PATCH, f'Unexpected model output: {shape}')
    data = root / 'Processed_Data/CoronaCases128'
    print('Training patients:', train, flush=True)
    print('Development-validation patients:', val, flush=True)
    print('Reserved IDs (not opened):', reserved, flush=True)
    print('Checkpoint:', checkpoint_path, flush=True)
    print('Checkpoint SHA256:', digest(checkpoint_path), flush=True)
    print('Device:', device, flush=True)
    file_hashes = {}
    # Check one case at a time; do not load reserved data, even for preflight.
    for i, case in enumerate(train + val):
        path = data / f'{case}.npz'
        x, target = load_case(path)
        modified, mask = insert(x, target, np.random.default_rng(args.seed + i))
        require(np.array_equal(x[1:], modified[1:]), 'Anatomy channels changed.')
        file_hashes[case] = digest(path)
        print(f'CHECK {case}: shape={target.shape}; insertion_voxels={mask.sum()}', flush=True)
    print('PREFLIGHT PASSED. Reserved image/label files were not opened.', flush=True)
    if args.check_only:
        return
    out = root / 'Synthetic_Experiments' / ('adaptation_3d_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir(parents=True, exist_ok=False)
    shutil.copy2(Path(__file__), out / 'synthetic_adaptation_used.py')
    print('Output:', out, flush=True)
    config = dict(scope='SYNTHETIC OPACITY ADAPTATION; NOT HEMORRHAGE VALIDATION',
                  train=train, validation=val, reserved_ids_not_opened=reserved,
                  seed=args.seed, epochs=args.epochs, steps=args.steps, learning_rate=args.lr,
                  patch_size=PATCH, threshold=.5, device=str(device),
                  base_checkpoint=str(checkpoint_path), base_checkpoint_sha256=digest(checkpoint_path),
                  script_sha256=digest(Path(__file__)),
                  versions=dict(python=sys.version, numpy=np.__version__, torch=str(torch.__version__)),
                  prepared_file_sha256=file_hashes, input_channels='CT + supplied lung + existing distance',
                  target='Union of existing infection labels and exact synthetic insertion support',
                  resolution='Prepared model grid; voxel-based shapes; no physical volume claims',
                  checkpoint_selection='Mean of original-infection Dice and synthetic-union Dice on fixed development validation bank',
                  validation_status='Development/tuning only. Patients may have been evaluated in earlier work.',
                  comparison='Same 3D checkpoint before and after fine-tuning; earlier 2D model is not this baseline',
                  limitations=['Synthetic opacity, not a clinically validated contusion generator.',
                               'Supplied anatomy and infection annotations used during dataset construction.',
                               'No held-out real hemorrhage evaluation; no new independent test claim.',
                               'Metrics are on 128x128 in-plane model grid.',
                               'Changed predictions outside insertion are not automatically false positives.',
                               'No threshold sweep or postprocessing selected on these validation results.'])
    (out / 'config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
    bank = {}
    for i, case in enumerate(val):
        x, y = load_case(data / f'{case}.npz')
        syn, mask = insert(x, y, np.random.default_rng(500000 + args.seed + i))
        np.savez_compressed(out / f'{case}_synthetic_reference.npz', ct=syn[0], insertion=mask.astype(np.uint8),
                            union_target=(y | mask).astype(np.uint8))
        bank[case] = (x, y, syn, mask)
    history, all_rows = [], []
    baseline = {}

    def evaluate(stage, epoch):
        rows = []
        for case, (x, y, syn, support) in bank.items():
            print(f'{stage} epoch {epoch} | {case} | ORIGINAL', flush=True)
            p_original = infer(model, x, torch, device)
            print(f'{stage} epoch {epoch} | {case} | SYNTHETIC', flush=True)
            p_syn = infer(model, syn, torch, device)
            a, b = p_original >= .5, p_syn >= .5
            added = b & ~a
            m0, m1, mi = metric(a, y), metric(b, y | support), metric(added, support)
            row = dict(stage=stage, epoch=epoch, case=case, original_dice=m0['dice'],
                       synthetic_union_dice=m1['dice'], added_vs_insertion_dice=mi['dice'],
                       insertion_coverage=float((b & support).sum() / support.sum()),
                       original_insertion_coverage=float((a & support).sum() / support.sum()),
                       mean_probability_inside_insertion=float(p_syn[support].mean()),
                       newly_predicted_outside_insertion=int((added & ~support).sum()),
                       insertion_voxels=int(support.sum()))
            rows.append(row)
            print(json.dumps(row), flush=True)
            if stage == 'baseline':
                baseline[case] = b.copy()
            np.savez_compressed(out / f'{case}_latest_predictions.npz', original_probability=p_original,
                                synthetic_probability=p_syn, insertion=support.astype(np.uint8))
            plot_case(out, case, x, syn, support, baseline[case], b)
        all_rows.extend(rows)
        write_csv(out / 'development_metrics.csv', all_rows)
        return float(np.mean([.5 * (r['original_dice'] + r['synthetic_union_dice']) for r in rows]))

    t0 = time.perf_counter()
    best = evaluate('baseline', 0)
    base_score = best
    # Baseline is eligible to win: no forced claim of improvement.
    torch.save({'model_state_dict': {k: v.cpu().clone() for k, v in model.state_dict().items()},
                'config': config, 'epoch': 0, 'selection_score': best}, out / 'best_model.pt')
    best_epoch = 0
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    rng = np.random.default_rng(args.seed)
    training = {case: load_case(data / f'{case}.npz') for case in train}
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        order = np.resize(np.arange(len(train)), args.steps); rng.shuffle(order)
        for step, index in enumerate(order, 1):
            full, target = training[train[int(index)]]
            # 50% original samples preserve the original task. Synthetic samples
            # are centered on eligible aerated lung; never conditioned on val.
            synthetic = step % 2 == 0
            pool = ((full[1] > .5) & (target == 0) & (full[0] >= 50/1400) & (full[0] <= 450/1400)
                    if synthetic else target)
            points = np.flatnonzero(pool)
            if len(points) and (synthetic or rng.random() < .7):
                c = np.unravel_index(rng.choice(points), target.shape)
                pos = [int(np.clip(v-p//2, 0, s-p)) for v, p, s in zip(c, PATCH, target.shape)]
            else:
                pos = [int(rng.integers(s-p+1)) for s, p in zip(target.shape, PATCH)]
            region = tuple(slice(a, a+p) for a, p in zip(pos, PATCH))
            x, y = full[(slice(None),) + region].copy(), target[region].copy()
            if synthetic:
                x, support = insert(x, y, rng)
                y |= support
            for axis in (1, 2):
                if rng.random() < .5:
                    x = np.flip(x, axis=axis+1); y = np.flip(y, axis=axis)
            xx = torch.from_numpy(np.ascontiguousarray(x))[None].to(device)
            yy = torch.from_numpy(np.ascontiguousarray(y, dtype=np.float32))[None, None].to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(xx)
            prob = torch.sigmoid(logits)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, yy)
            loss += 1 - (2*(prob*yy).sum()+1) / (prob.sum()+yy.sum()+1)
            require(torch.isfinite(loss).item(), 'Nonfinite loss.')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
            optimizer.step()
            losses.append(float(loss.item()))
            if step % 10 == 0 or step == args.steps:
                print(f'Epoch {epoch}/{args.epochs} step {step}/{args.steps}: loss {np.mean(losses):.4f}', flush=True)
        score = evaluate('adapted', epoch)
        history.append(dict(epoch=epoch, loss=float(np.mean(losses)), development_selection_score=score))
        write_csv(out / 'history.csv', history)
        if score > best:
            best, best_epoch = score, epoch
            torch.save({'model_state_dict': {k: v.cpu().clone() for k, v in model.state_dict().items()},
                        'config': config, 'epoch': epoch, 'selection_score': best}, out / 'best_model.pt')
        torch.save({'model_state_dict': {k: v.cpu().clone() for k, v in model.state_dict().items()},
                    'config': config, 'epoch': epoch}, out / 'last_model.pt')
    # Publish plots and probabilities of the selected model, not the last epoch.
    selected = torch.load(out / 'best_model.pt', map_location='cpu', weights_only=True)
    model.load_state_dict(selected['model_state_dict'])
    evaluate('selected', best_epoch)
    summary = dict(baseline_selection_score=base_score, best_development_selection_score=best,
                   selected_epoch=best_epoch, selected_baseline=(best_epoch == 0),
                   runtime_seconds=time.perf_counter()-t0, reserved_files_opened=False,
                   scope=config['scope'], independent_test_performed=False)
    (out / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2), flush=True)
    print('SYNTHETIC ADAPTATION FINISHED:', out, flush=True)


if __name__ == '__main__':
    main()
