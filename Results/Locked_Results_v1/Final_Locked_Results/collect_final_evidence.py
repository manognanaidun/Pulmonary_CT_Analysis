"""Collect small result evidence and audit saved refinement predictions; no training."""
import argparse,csv,json,hashlib,shutil,zipfile
from pathlib import Path
from datetime import datetime
import numpy as np

def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);args=p.parse_args()
 root=args.root.resolve();stamp=datetime.now().strftime('%Y%m%d_%H%M%S_%f')
 out=root/'Final_Deliverables'/('Locked_Evidence_'+stamp);out.mkdir(parents=True,exist_ok=False)
 copied=[];errors=[]
 sources=[]
 for sub in ['Experiments','Results','Synthetic_Experiments','Documentation']:
  folder=root/sub
  if not folder.exists():continue
  for f in folder.rglob('*'):
   if not f.is_file():continue
   if f.suffix.lower() not in {'.json','.csv','.md','.txt'}:continue
   if f.stat().st_size>2_000_000:continue
   if sub=='Experiments' and not any(s in f.name.lower() for s in ['config','split','summary','metric','protocol']):continue
   sources.append(f)
 for f in [root/'checkpoint_manifest.csv']:
  if f.is_file():sources.append(f)
 for f in sources:
  rel=f.relative_to(root);dest=out/'evidence'/rel;dest.parent.mkdir(parents=True,exist_ok=True)
  shutil.copy2(f,dest);copied.append(dict(path=str(rel),sha256=sha(f),bytes=f.stat().st_size))
 # This static search flags mentions, not actual prior access or leakage.
 mentions=[]
 code=root/'Code'
 if code.exists():
  for f in code.rglob('*.py'):
   try:
    for n,line in enumerate(f.read_text(encoding='utf-8-sig').splitlines(),1):
     if any(k in line for k in ['coronacases_009','coronacases_010','reserved','heldout']):
      mentions.append(dict(file=str(f.relative_to(root)),line=n,text=line[:350]))
   except Exception as e:errors.append(str(f)+': '+str(e))
 (out/'split_mentions_REVIEW_ONLY.json').write_text(json.dumps(mentions,indent=2))
 audits=[]
 try:
  import sys
  sys.path.insert(0,str(Path(__file__).parent/'Code'))
  import refine_synthetic_predictions as ref
  run=root/'Synthetic_Experiments/adaptation_3d_20261126_233406_269334'
  cfg=json.loads((run/'config.json').read_text())
  for case in cfg['validation']:
   f=root/'Processed_Data/CoronaCases128'/f'{case}.npz'
   if sha(f)!=cfg['prepared_file_sha256'][case]:raise ValueError('Prepared hash differs: '+case)
   with np.load(f,allow_pickle=False) as d:ct=d['ct'].astype(np.float32);lung=d['lung']>0;target=d['target']>0
   with np.load(run/f'{case}_synthetic_reference.npz',allow_pickle=False) as d:syn=d['ct'].astype(np.float32);ins=d['insertion']>0;union=d['union_target']>0
   with np.load(run/f'{case}_latest_predictions.npz',allow_pickle=False) as d:p0=d['original_probability'].astype(np.float32);p1=d['synthetic_probability'].astype(np.float32)
   assert ct.shape==lung.shape==target.shape==syn.shape==ins.shape==union.shape==p0.shape==p1.shape
   assert np.array_equal(union,target|ins) and not (target&ins).any()
   # Insertion equality verifies the reported changed-voxel support on prepared CT.
   assert np.array_equal(syn!=ct,ins)
   a,_=ref.refine(ct,lung,p0);b,_=ref.refine(syn,lung,p1)
   matches=[]
   for saved in (run/'Refinement').glob(f'*/{case}_refined_masks.npz'):
    with np.load(saved,allow_pickle=False) as d:
     same=np.array_equal(a,d['original']>0) and np.array_equal(b,d['synthetic']>0) and np.array_equal(ins,d['insertion']>0)
    matches.append(dict(file=str(saved.relative_to(root)),matches_recomputed_refinement=bool(same)))
   audits.append(dict(case=case,prepared_hash_verified=True,exact_support_verified=True,original_dice=ref.metrics(a,target)['dice'],synthetic_union_dice=ref.metrics(b,union)['dice'],insertion_coverage=float(b[ins].mean()),added_vs_insertion_dice=ref.metrics(b&~a,ins)['dice'],saved_mask_comparisons=matches))
 except Exception as e:errors.append('Saved-prediction audit: '+repr(e))
 status=dict(copied_files=len(copied),saved_prediction_audits=audits,errors=errors,
             limitations=['No model inference rerun.','Split mentions require manual interpretation.','Historical training access cannot be proven from static logs.','Not all historical figures are regenerated or verified.'])
 (out/'audit_summary.json').write_text(json.dumps(status,indent=2))
 (out/'file_manifest.json').write_text(json.dumps(copied,indent=2))
 archive=out.with_suffix('.zip')
 with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
  for f in out.rglob('*'):
   if f.is_file():z.write(f,f.relative_to(out))
 print(json.dumps(status,indent=2));print('UPLOAD THIS ZIP:',archive)

if __name__=='__main__':main()
