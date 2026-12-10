import argparse
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression,Ridge
from sklearn.metrics import brier_score_loss
from clean_data import load

def features():
 return ColumnTransformer([('num',StandardScaler(),['log_human_minutes']),('cat',OneHotEncoder(handle_unknown='ignore'),['alias'])])
def main():
 p=argparse.ArgumentParser();p.add_argument('archive');p.add_argument('--output',default='results');a=p.parse_args();o=Path(a.output);o.mkdir(exist_ok=True,parents=True)
 d=load(a.archive);d=d[d.valid_reliability].copy(); rows=[];cal=[];boot=[];cost=[];rng=np.random.default_rng(5200)
 for name,s in [('primary',d[d.primary_sample].copy()),('broad',d.copy())]:
  s['p']=np.nan;s['cost_pred']=np.nan
  for tr,te in GroupKFold(5).split(s,groups=s.task_id):
   train=s.iloc[tr];test=s.iloc[te];m=make_pipeline(features(),LogisticRegression(max_iter=2000));m.fit(train,train.score_binarized);s.iloc[te,s.columns.get_loc('p')]=m.predict_proba(test)[:,1]
   c=train[train.valid_cost];m=make_pipeline(features(),Ridge(alpha=10,solver='lsqr'));m.fit(c,np.log(c.generation_cost));smear=np.exp(np.log(c.generation_cost)-m.predict(c)).mean();s.iloc[te,s.columns.get_loc('cost_pred')]=np.exp(m.predict(test))*smear
  for b,k in s.groupby(pd.cut(s.p,np.linspace(0,1,11),include_lowest=True),observed=True):cal.append(dict(sample=name,bin=str(b),n=len(k),tasks=k.task_id.nunique(),pred=k.p.mean(),observed=k.score_binarized.mean()))
  c=s[s.valid_cost];g=c.groupby(['task_id','alias'],as_index=False).agg(p=('p','mean'),y=('score_binarized','mean'),ai=('generation_cost','mean'),predcost=('cost_pred','mean'),h=('human_cost','mean'),minutes=('human_minutes','mean'))
  cost.append(dict(sample=name,pairs=len(g),mae=np.abs(g.ai-g.predcost).mean(),mean_actual=g.ai.mean(),mean_predicted=g.predcost.mean(),brier=brier_score_loss(s.score_binarized,s.p)))
  for subset,k in [('all',g),('over_one_minute',g[g.minutes>1])]:
   for v in [0,.25,.5]:
    for q in [1,.9,.75]:
     for loss in [1,2,5]:
      for margin in [0,.1]:
       h=k.copy();h['s']=h.h-h.predcost-v*h.h-(1-(h.p-margin).clip(0,1))*(q+(1-q)*loss)*h.h;h['obs']=h.h-h.ai-v*h.h-(1-h.y)*(q+(1-q)*loss)*h.h;h=h.sort_values(['s','alias'],ascending=[False,True]).drop_duplicates('task_id');h['delegate']=h.s>0;h['obs']=h.obs*h.delegate;h['s']=h.s.clip(lower=0)
       rows.append(dict(sample=name,subset=subset,v=v,q=q,loss_multiple=loss,margin=margin,tasks=len(h),delegate=h.delegate.mean(),predicted=h.s.sum()/h.h.sum(),accounting=h.obs.sum()/h.h.sum()))
       if subset=='all' and v==.25 and q in [1,.9] and loss==2 and margin==0:
        ix=rng.integers(0,len(h),(2000,len(h)));rat=h.obs.to_numpy()[ix].sum(axis=1)/h.h.to_numpy()[ix].sum(axis=1);boot.append(dict(sample=name,q=q,estimate=h.obs.sum()/h.h.sum(),lo=np.quantile(rat,.025),hi=np.quantile(rat,.975)))
 for n,r in [('robustness_scenarios',rows),('calibration',cal),('cost_validation',cost),('conditional_bootstrap',boot)]:pd.DataFrame(r).to_csv(o/f'{n}.csv',index=False)
if __name__=='__main__':main()
