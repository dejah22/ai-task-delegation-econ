"""Nested task-grouped validation of reliability and cost-informed policies."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import brier_score_loss, roc_auc_score
from clean_data import load


def pipeline(spec, estimator):
    cols = {'duration': [], 'model': ['alias'], 'family': ['alias', 'task_family']}[spec]
    return make_pipeline(ColumnTransformer([
        ('duration', StandardScaler(), ['log_human_minutes']),
        ('categories', OneHotEncoder(handle_unknown='ignore'), cols)]), estimator)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive')
    parser.add_argument('--output', default='results')
    args = parser.parse_args()
    out = Path(args.output); out.mkdir(parents=True, exist_ok=True)
    data = load(args.archive); data = data[data.valid_reliability]
    metrics, folds, policies = [], [], []
    for name, sample in [('primary', data[data.primary_sample]), ('broad', data)]:
        s = sample.reset_index(drop=True).copy()
        s['p'] = np.nan; s['cost'] = np.nan; s['eligible'] = False
        for fold, (tr, te) in enumerate(GroupKFold(5).split(s, groups=s.task_id), 1):
            train, test = s.iloc[tr], s.iloc[te]
            scores = {}
            for spec in ['duration', 'model', 'family']:
                pred = np.zeros(len(train))
                for a, b in GroupKFold(4).split(train, groups=train.task_id):
                    fit = pipeline(spec, LogisticRegression(max_iter=2000)).fit(train.iloc[a], train.iloc[a].score_binarized)
                    pred[b] = fit.predict_proba(train.iloc[b])[:, 1]
                scores[spec] = brier_score_loss(train.score_binarized, pred)
            spec = min(scores, key=scores.get)
            fit = pipeline(spec, LogisticRegression(max_iter=2000)).fit(train, train.score_binarized)
            s.loc[te, 'p'] = fit.predict_proba(test)[:, 1]
            c = train[train.valid_cost]
            cost = pipeline('model', Ridge(alpha=10, solver='lsqr')).fit(c, np.log(c.generation_cost))
            smear = np.exp(np.log(c.generation_cost)-cost.predict(c)).mean()
            s.loc[te, 'cost'] = np.exp(cost.predict(test))*smear
            support = c.groupby('alias').human_minutes.agg(['min','max'])
            s.loc[te, 'eligible'] = (test.human_minutes.ge(test.alias.map(support['min'])) & test.human_minutes.le(test.alias.map(support['max']))).to_numpy()
            folds.append(dict(sample=name, fold=fold, selected=spec, test_tasks=test.task_id.nunique(), **scores))
        metrics.append(dict(sample=name, brier=brier_score_loss(s.score_binarized,s.p), auc=roc_auc_score(s.score_binarized,s.p)))
        g = s[s.valid_cost].groupby(['task_id','alias'],as_index=False).agg(p=('p','mean'),y=('score_binarized','mean'),ai=('generation_cost','mean'),cost=('cost','mean'),h=('human_cost','mean'),eligible=('eligible','all'))
        for v,q,l in [(0.25,1,2),(0.25,.9,2),(0.25,.9,5)]:
            k=g.copy(); k['s']=k.h-k.cost-v*k.h-(1-k.p)*(q+(1-q)*l)*k.h
            k['obs']=k.h-k.ai-v*k.h-(1-k.y)*(q+(1-q)*l)*k.h
            for restriction in [False,True]:
                j=k.copy(); j.loc[restriction & ~j.eligible,'s']=-np.inf
                j=j.sort_values(['s','alias'],ascending=[False,True]).drop_duplicates('task_id'); take=j.s>0
                policies.append(dict(sample=name,v=v,q=q,loss=l,support_restricted=restriction,tasks=len(j),delegated=int(take.sum()),predicted=j.s.clip(lower=0).sum()/j.h.sum(),accounting=j.obs.where(take,0).sum()/j.h.sum(),equal_task_accounting=(j.obs.where(take,0)/j.h).mean()))
    for name, rows in [('nested_metrics',metrics),('nested_folds',folds),('nested_policy',policies)]:
        pd.DataFrame(rows).to_csv(out/f'{name}.csv',index=False)
        print(pd.DataFrame(rows).to_string(index=False))

if __name__ == '__main__':
    main()
