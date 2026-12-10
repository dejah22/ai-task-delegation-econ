import argparse
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from clean_data import load

def main():
 p=argparse.ArgumentParser();p.add_argument('archive');p.add_argument('--output',default='results');a=p.parse_args();o=Path(a.output);o.mkdir(exist_ok=True,parents=True)
 d=load(a.archive);d=d[d.valid_reliability].copy();rows=[]; bins=[]; models=[]; audits=[]
 for name,s in [('primary',d[d.primary_sample].copy()),('broad',d.copy())]:
  s['pred']=np.nan
  for tr,te in GroupKFold(5).split(s,s.score_binarized,s.task_id):
   pre=ColumnTransformer([('num',StandardScaler(),['log_human_minutes']),('cat',OneHotEncoder(handle_unknown='ignore'),['alias'])]);pipe=make_pipeline(pre,LogisticRegression(C=1,max_iter=2000));pipe.fit(s.iloc[tr],s.iloc[tr].score_binarized);s.iloc[te,s.columns.get_loc('pred')]=pipe.predict_proba(s.iloc[te])[:,1]
  # Use positive-cost subset for both costs and realized outcomes; predictions trained on all valid reliability runs.
  c=s[s.valid_cost].copy();g=c.groupby(['task_id','alias'],as_index=False).agg(p=('pred','mean'),success=('score_binarized','mean'),ai=('generation_cost','mean'),human=('human_cost','mean'),minutes=('human_minutes','mean'),runs=('run_id','size'))
  assert (g.human>0).all();g['break_even_verification']=g.p*g.human-g.ai;g['max_verification_share']=g.break_even_verification/g.human
  audits.append(dict(sample=name,runs=len(c),pairs=len(g),tasks=g.task_id.nunique(),models=g.alias.nunique(),mean_pred=g.p.mean(),mean_success=g.success.mean()))
  for v in [0,.1,.25,.5,1]:
   h=g.copy();h['verification']=v*h.human;h['threshold']=(h.ai+h.verification)/h.human;h['saving']=h.p*h.human-h.ai-h.verification;h['observed_saving']=h.success*h.human-h.ai-h.verification;h['delegate']=h.saving>0;h['policy_saving']=h.saving.clip(lower=0);h['observed_policy_saving']=h.observed_saving*h.delegate
   # Ex post cost oracle: observed task/model mean costs are not available prospectively.
   best=h.sort_values(['saving','alias'],ascending=[False,True]).drop_duplicates('task_id');best=best.assign(policy_saving=best.saving.clip(lower=0),observed_policy_saving=best.observed_saving*(best.saving>0))
   for unit,k in [('pair',h),('task_best_observed_cost',best)]:
    rows.append(dict(sample=name,verification_share=v,unit=unit,n=len(k),delegate_share=(k.saving>0).mean(),mean_expected_saving=k.policy_saving.mean(),mean_observed_saving=k.observed_policy_saving.mean(),aggregate_expected_saving_share=k.policy_saving.sum()/k.human.sum(),aggregate_observed_saving_share=k.observed_policy_saving.sum()/k.human.sum()))
   if v==.25:
    h['duration']=pd.cut(h.minutes,[0,1,10,60,240,np.inf]);
    for b,k in h.groupby('duration',observed=True): bins.append(dict(sample=name,duration=str(b),pairs=len(k),tasks=k.task_id.nunique(),delegate_share=k.delegate.mean(),mean_expected_saving=k.policy_saving.mean()))
    for m,k in h.groupby('alias'): models.append(dict(sample=name,model=m,tasks=len(k),delegate_share=k.delegate.mean(),mean_expected_saving=k.policy_saving.mean()))
  g.to_csv(o/f'{name}_pair_estimates.csv',index=False)
 for n,r in [('policy_summary',rows),('duration_policy',bins),('model_policy',models),('audit',audits)]:pd.DataFrame(r).to_csv(o/f'{n}.csv',index=False)
 print(pd.DataFrame(audits).to_string(index=False));print(pd.DataFrame(rows).to_string(index=False))
if __name__=='__main__':main()
