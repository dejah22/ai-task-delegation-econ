import argparse
from pathlib import Path
import numpy as np,pandas as pd,statsmodels.api as sm,statsmodels.formula.api as smf
from sklearn.model_selection import GroupKFold
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score,brier_score_loss,log_loss
from clean_data import load

def main():
 p=argparse.ArgumentParser();p.add_argument('archive');p.add_argument('--output',default='results');a=p.parse_args();o=Path(a.output);o.mkdir(parents=True,exist_ok=True)
 d=load(a.archive);d=d[d.valid_reliability].copy(); rows=[];cv=[]
 for name,s in [('primary',d[d.primary_sample]),('broad',d)]:
  for spec,rhs in [('duration','log_human_minutes'),('model','log_human_minutes+C(alias)'),('family','log_human_minutes+C(alias)+C(task_family)')]:
   m=smf.glm('score_binarized~'+rhs,s,family=sm.families.Binomial()).fit(cov_type='cluster',cov_kwds={'groups':s.task_id},maxiter=100)
   b=m.params['log_human_minutes'];se=m.bse['log_human_minutes']; rows.append(dict(sample=name,spec=spec,n=len(s),tasks=s.task_id.nunique(),beta=b,se=se,p=m.pvalues['log_human_minutes'],lo=b-1.96*se,hi=b+1.96*se,odds_ratio_doubling=np.exp(b*np.log(2)),converged=m.converged,max_abs_coef=abs(m.params).max(),rank=np.linalg.matrix_rank(m.model.exog),columns=len(m.params)))
   pd.DataFrame({'coef':m.params,'se':m.bse,'p':m.pvalues}).to_csv(o/f'{name}_{spec}_coefficients.csv')
  for spec,cols in [('duration',[]),('model',['alias']),('family',['alias','task_family'])]:
   pred=np.zeros(len(s));base=np.zeros(len(s));y=s.score_binarized.to_numpy();groups=s.task_id.to_numpy()
   for tr,te in GroupKFold(5).split(s,y,groups):
    pre=ColumnTransformer([('num',StandardScaler(),['log_human_minutes']),('cat',OneHotEncoder(handle_unknown='ignore'),cols)])
    pipe=make_pipeline(pre,LogisticRegression(C=1,max_iter=2000));pipe.fit(s.iloc[tr],y[tr]);pred[te]=pipe.predict_proba(s.iloc[te])[:,1];base[te]=y[tr].mean()
   cv.append(dict(sample=name,spec=spec,auc=roc_auc_score(y,pred),brier=brier_score_loss(y,pred),logloss=log_loss(y,pred),baseline_brier=brier_score_loss(y,base)))
 pd.DataFrame(rows).to_csv(o/'regression_summary.csv',index=False);pd.DataFrame(cv).to_csv(o/'validation.csv',index=False)
 print(pd.DataFrame(rows).to_string(index=False));print(pd.DataFrame(cv).to_string(index=False))
if __name__=='__main__':main()
