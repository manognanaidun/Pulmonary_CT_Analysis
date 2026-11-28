import json,csv,shutil,hashlib
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
out=Path(__file__).resolve().parents[1]
source=out/'Evidence/robustness_console_log.txt'
rows=[json.loads(line) for line in source.read_text().splitlines() if line.startswith('{')]
assert len(rows)==24
pairs={}
for row in rows:
 key=(row['case'],row['seed']);pairs.setdefault(key,{})[row['method']]=row
assert len(pairs)==12 and all(set(v)=={'baseline','fixed_refinement'} for v in pairs.values())
keys=['insertion_coverage','added_vs_insertion_dice','synthetic_union_dice','added_outside_insertion']
def csvwrite(path,rr):
 with path.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)
csvwrite(out/'Tables/all_synthetic_results.csv',rows)
aggregates=[]
for case in ['coronacases_007','coronacases_008','both_patients_equal_weight']:
 for method in ['baseline','fixed_refinement']:
  rr=[r for r in rows if r['method']==method and (case.startswith('both') or r['case']==case)]
  v=dict(group=case,method=method,patients=2 if case.startswith('both') else 1,variants=len(rr))
  for k in keys:
   values=[r[k] for r in rr]
   v[k+'_mean']=float(np.mean(values));v[k+'_min']=min(values);v[k+'_max']=max(values)
  aggregates.append(v)
csvwrite(out/'Tables/synthetic_summary.csv',aggregates)
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'savefig.facecolor':'white'})
fig,axes=plt.subplots(2,2,figsize=(11,8),layout='constrained')
for ax,(k,title,scale) in zip(axes.flat,[('insertion_coverage','Insertion coverage (%)',100),('added_vs_insertion_dice','Added-prediction Dice',1),('synthetic_union_dice','Infection + insertion Dice',1),('added_outside_insertion','Added predictions outside insertion (voxels)',1)]):
 for i,case in enumerate(['coronacases_007','coronacases_008']):
  for j,((patient,seed),v) in enumerate(sorted(pairs.items())):
   if patient!=case:continue
   offset=(-.15 if i==0 else .15)+(j%6-2.5)*.012
   ax.plot([offset,1+offset],[v['baseline'][k]*scale,v['fixed_refinement'][k]*scale],'-o',color=['#2679a9','#c16b26'][i],alpha=.65,markersize=4,label=f'Patient {case[-3:]}' if j%6==0 else None)
 ax.set_xticks([0,1],['Baseline','Fixed refinement']);ax.set_xlim(-.4,1.4);ax.set_title(title)
 if k in ['insertion_coverage','added_vs_insertion_dice','synthetic_union_dice']:ax.set_ylim(0,scale)
 ax.grid(axis='y',alpha=.2)
axes.flat[0].legend(fontsize=8)
fig.suptitle('Synthetic-opacity development benchmark: all 12 paired examples\nTwo patients, six fixed seeds each; variants are not independent patients',fontsize=12)
fig.savefig(out/'Figures/01_all_paired_results.png',dpi=220);fig.savefig(out/'Figures/01_all_paired_results.pdf');plt.close(fig)
auto=[dict(metric='Automatic lung Dice',value=.9611539282638493),dict(metric='Infection Dice: supplied lung',value=.6876501727704196),dict(metric='Infection Dice: automatic lung',value=.49517653209600526)]
csvwrite(out/'Tables/automatic_pipeline_means.csv',auto)
fig,ax=plt.subplots(figsize=(8,4.4),layout='constrained')
bars=ax.barh([r['metric'] for r in auto],[r['value'] for r in auto],color=['#777777','#2679a9','#c16b26'])
ax.invert_yaxis();ax.set_xlim(0,1.07);ax.set_xlabel('Mean Dice (two development patients)')
for b,r in zip(bars,auto):ax.text(r['value']+.012,b.get_y()+b.get_height()/2,f"{r['value']:.3f}",va='center')
ax.set_title('Automatic lung masks: downstream infection performance\nSeparate 2D experiment; supplied-mask training, threshold 0.5',fontsize=11)
fig.savefig(out/'Figures/02_automatic_pipeline.png',dpi=220);fig.savefig(out/'Figures/02_automatic_pipeline.pdf');plt.close(fig)
print('Regenerated quantitative figures and tables from the preserved log.')
