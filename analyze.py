"""Produce descriptive tables and figures; no causal or fitted-model claims."""
import argparse
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from clean_data import load

def analyze(archive, output='results'):
    out=Path(output); out.mkdir(parents=True,exist_ok=True); d=load(archive)
    audit=[]
    for name,s in [('broad',d),('primary',d[d.primary_sample])]:
        r=s[s.valid_reliability]; c=s[s.valid_cost]
        audit.append(dict(sample=name,runs=len(s),tasks=s.task_id.nunique(),families=s.task_family.nunique(),models=s.alias.nunique(),reliability_runs=len(r),success_rate=r.score_binarized.mean(),zero_cost=s.generation_cost.eq(0).sum(),missing_cost=s.generation_cost.isna().sum(),negative_cost=s.generation_cost.lt(0).sum(),positive_cost_runs=len(c),mean_ai_cost=c.generation_cost.mean(),median_ai_cost=c.generation_cost.median(),mean_human_cost=c.human_cost.mean(),median_human_cost=c.human_cost.median(),mean_human_minutes=r.human_minutes.mean()))
        r.groupby('alias').agg(runs=('run_id','size'),tasks=('task_id','nunique'),success_rate=('score_binarized','mean')).to_csv(out/f'{name}_models.csv')
        b=r.groupby('duration_bin',observed=True).agg(runs=('run_id','size'),tasks=('task_id','nunique'),success_rate=('score_binarized','mean')); b.to_csv(out/f'{name}_duration.csv')
        m=c.groupby('alias').agg(runs=('run_id','size'),tasks=('task_id','nunique'),successes=('score_binarized','sum'),total_ai_cost=('generation_cost','sum'),total_human_cost=('human_cost','sum')); m['cost_per_success']=m.total_ai_cost/m.successes.where(m.successes.gt(0)); m.to_csv(out/f'{name}_costs.csv')
        r.groupby('task_id').agg(runs=('run_id','size'),models=('alias','nunique'),success_rate=('score_binarized','mean')).to_csv(out/f'{name}_task_repeats.csv')
        fig,ax=plt.subplots(figsize=(7,4)); b.success_rate.plot.bar(ax=ax,rot=0); ax.set(ylabel='Observed success rate',xlabel='Human completion time',ylim=(0,1),title=f'{name.title()} sample: success by duration'); fig.tight_layout(); fig.savefig(out/f'{name}_duration.png',dpi=160); plt.close(fig)
        fig,ax=plt.subplots(figsize=(7,4)); ax.scatter(c.human_cost,c.generation_cost,alpha=.12,s=8); ax.set(xscale='log',yscale='log',xlabel='Estimated human cost ($)',ylabel='Recorded AI generation cost ($)',title=f'{name.title()} sample: positive recorded costs'); fig.tight_layout(); fig.savefig(out/f'{name}_cost.png',dpi=160); plt.close(fig)
    pd.DataFrame(audit).to_csv(out/'sample_audit.csv',index=False)
    d.groupby(['task_source','task_family','primary_sample']).agg(runs=('run_id','size'),tasks=('task_id','nunique'),zero_cost=('generation_cost',lambda x:x.eq(0).sum())).to_csv(out/'family_audit.csv')
    print(pd.DataFrame(audit).to_string(index=False))
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('archive'); p.add_argument('--output',default='results'); a=p.parse_args(); analyze(a.archive,a.output)
