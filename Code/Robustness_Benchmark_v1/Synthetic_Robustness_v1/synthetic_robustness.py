"""Fixed six-seed development stress test; no training or parameter selection."""
import argparse
import json
import sys
from pathlib import Path
from datetime import datetime
import numpy as np
import synthetic_adaptation as a
import refine_synthetic_predictions as r

SEEDS = (1103, 2207, 3301, 4409, 5501, 6607)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--run', type=Path, required=True)
    args = p.parse_args()
    root, run = args.root.resolve(), args.run.resolve()
    cfg = json.loads((run/'config.json').read_text())
    summary = json.loads((run/'summary.json').read_text())
    a.require(summary['selected_baseline'] and summary['selected_epoch'] == 0,
              'This benchmark expects the previously selected baseline epoch 0.')
    split = json.loads((root/'Experiments/coronacases_development_split.json').read_text())
    cases = cfg['validation']
    a.require(set(cases)==set(split['validation']), 'Validation split changed.')
    a.require(not set(cases)&set(split['train']+split['reserved']), 'Overlapping split.')
    checkpoint = Path(cfg['base_checkpoint'])
    a.require(a.digest(checkpoint)==cfg['base_checkpoint_sha256'], 'Checkpoint hash changed.')
    sys.path.insert(0, str(root/'Code'))
    import torch
    from compact_swin3d import CompactSwin3D
    torch.set_num_threads(4)
    torch.manual_seed(73)
    torch.use_deterministic_algorithms(True)
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    a.require(set(state['config']['validation'])==set(cases), 'Checkpoint split differs.')
    model = CompactSwin3D(in_channels=3, dim=16)
    model.load_state_dict(state['model_state_dict'], strict=True)
    model.eval()
    out = run/'Robustness'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True)
    protocol = dict(scope='SYNTHETIC DEVELOPMENT ROBUSTNESS; NOT HEMORRHAGE VALIDATION',
                    cases=cases, seeds=SEEDS, refinement=r.SETTINGS,
                    checkpoint_sha256=a.digest(checkpoint), threshold=.5,
                    reserved_files_opened=False, parameter_search=False,
                    note='Seeds vary generator draws jointly; not a balanced size/intensity study. Variants are not independent patients.',
                    source_config=cfg, versions=dict(numpy=np.__version__, torch=str(torch.__version__)))
    (out/'protocol.json').write_text(json.dumps(protocol, indent=2))
    import shutil
    for filename in ('synthetic_robustness.py','synthetic_adaptation.py','refine_synthetic_predictions.py'):
        shutil.copy2(Path(__file__).parent/filename, out/filename)
    rows, failures = [], []
    for case in cases:
        path = root/'Processed_Data/CoronaCases128'/f'{case}.npz'
        a.require(a.digest(path)==cfg['prepared_file_sha256'][case], 'Prepared data changed.')
        x, target = a.load_case(path)
        print('Original inference:', case, flush=True)
        p0 = a.infer(model, x, torch, torch.device('cpu'))
        original = [p0 >= .5, r.refine(x[0], x[1]>.5, p0)[0]]
        for seed in SEEDS:
            print('Synthetic inference:', case, 'seed', seed, flush=True)
            try:
                modified, insertion = a.insert(x, target, np.random.default_rng(seed))
            except ValueError as error:
                failures.append(dict(case=case, seed=seed, error=str(error)))
                (out/'failures.json').write_text(json.dumps(failures, indent=2))
                continue
            prob = a.infer(model, modified, torch, torch.device('cpu'))
            masks = [prob>=.5, r.refine(modified[0], modified[1]>.5, prob)[0]]
            union = target | insertion
            for method, old, new in zip(('baseline','fixed_refinement'), original, masks):
                added = new & ~old
                row = dict(case=case, seed=seed, method=method,
                           inserted_voxels=int(insertion.sum()),
                           mean_inserted_normalized_intensity=float(modified[0][insertion].mean()),
                           original_dice=a.metric(old,target)['dice'],
                           synthetic_union_dice=a.metric(new,union)['dice'],
                           insertion_coverage=float(new[insertion].mean()),
                           original_insertion_coverage=float(old[insertion].mean()),
                           added_vs_insertion_dice=a.metric(added,insertion)['dice'],
                           added_outside_insertion=int((added & ~insertion).sum()))
                rows.append(row)
                print(json.dumps(row), flush=True)
            a.write_csv(out/'all_results.csv',rows)
    patient_rows=[]
    for case in cases:
        for method in ('baseline','fixed_refinement'):
            subset=[v for v in rows if v['case']==case and v['method']==method]
            if not subset: continue
            row=dict(case=case,method=method,completed_variants=len(subset))
            for key in ('original_dice','synthetic_union_dice','insertion_coverage','added_vs_insertion_dice','added_outside_insertion'):
                values=[v[key] for v in subset]
                row[key+'_mean']=float(np.mean(values))
                row[key+'_min']=float(np.min(values))
                row[key+'_max']=float(np.max(values))
            patient_rows.append(row)
    if patient_rows: a.write_csv(out/'patient_summary.csv',patient_rows)
    result=dict(completed_pairs=len(rows)//2,planned_pairs=len(cases)*len(SEEDS),
                failures=failures,patient_summaries=patient_rows,
                limitations=['Development patients already inspected; no independent test.',
                             'Six variants per patient do not increase the patient sample size.',
                             'Same generator family as previous development experiments.',
                             'Supplied anatomy channels required; no clinical diagnosis or physical volume claim.'])
    (out/'summary.json').write_text(json.dumps(result,indent=2))
    print('ROBUSTNESS COMPLETE:',out,flush=True)

if __name__=='__main__':
    main()
