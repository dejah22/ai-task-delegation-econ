"""Research prototype: fit benchmark models locally and compare expected costs."""
import argparse
import math
import pandas as pd
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression, Ridge
from robustness import features
from clean_data import load


def evaluate(human, ai, verification, p, detection, loss, margin=0):
    vals = [human, ai, verification, p, detection, loss, margin]
    if not all(math.isfinite(x) for x in vals) or human <= 0 or min(ai, verification, loss) < 0 or not all(0 <= x <= 1 for x in (p, detection, margin)):
        raise ValueError('Invalid cost or probability')
    adjusted = max(0., p-margin)
    failure = detection*human+(1-detection)*loss
    expected = ai+verification+(1-adjusted)*failure
    return dict(probability=p, adjusted_probability=adjusted, ai_cost=ai,
                expected_cost=expected, savings=human-expected,
                break_even_probability=1-(human-ai-verification)/failure if failure else None,
                max_verification=human-ai-(1-adjusted)*failure)


class Engine:
    def __init__(self, archive, sample='primary'):
        d=load(archive); d=d[d.valid_reliability]
        if sample == 'primary': d=d[d.primary_sample]
        elif sample != 'broad': raise ValueError('Unknown sample')
        c=d[d.valid_cost]
        self.reliability=make_pipeline(features(),LogisticRegression(max_iter=2000)).fit(d,d.score_binarized)
        self.cost=make_pipeline(features(),Ridge(alpha=10,solver='lsqr')).fit(c,np.log(c.generation_cost))
        self.smear=float(np.exp(np.log(c.generation_cost)-self.cost.predict(c)).mean())
        self.support=c.groupby('alias').human_minutes.agg(['min','max','size'])
        self.sample=sample

    def compare(self, minutes, human, verification, detection, loss, margin=0, models=None):
        if not math.isfinite(minutes) or minutes<=0: raise ValueError('Duration must be positive and finite')
        models=list(self.support.index if models is None else models)
        if not models: raise ValueError('Choose at least one model')
        if not set(models)<=set(self.support.index): raise ValueError('Unknown model or no positive-cost training data')
        x=pd.DataFrame({'alias':models,'log_human_minutes':np.log(minutes)})
        p=self.reliability.predict_proba(x)[:,1]; costs=np.exp(self.cost.predict(x))*self.smear
        rows=[]
        for alias,prob,cost in zip(models,p,costs):
            support=self.support.loc[alias]
            row=evaluate(human,float(cost),verification,float(prob),detection,loss,margin)
            row.update(model=alias,in_duration_support=bool(support['min']<=minutes<=support['max']),positive_cost_runs=int(support['size']))
            rows.append(row)
        table=pd.DataFrame(rows).sort_values(['expected_cost','model'])
        eligible=table[table.in_duration_support & (table.savings>0)]
        choice='human' if eligible.empty else str(eligible.iloc[0].model)
        return choice,table


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('archive');p.add_argument('--sample',choices=['primary','broad'],default='primary');p.add_argument('--minutes',type=float,required=True);p.add_argument('--human-cost',type=float,required=True);p.add_argument('--verification-cost',type=float,required=True);p.add_argument('--detection',type=float,required=True);p.add_argument('--loss',type=float,required=True);p.add_argument('--margin',type=float,default=0);p.add_argument('--models',nargs='+');p.add_argument('--output');a=p.parse_args()
    choice,table=Engine(a.archive,a.sample).compare(a.minutes,a.human_cost,a.verification_cost,a.detection,a.loss,a.margin,a.models)
    print('Research scenario only; not a validated deployment policy.');print('Recommended alternative:',choice);print(table.to_string(index=False))
    if a.output: table.to_csv(a.output,index=False)
if __name__=='__main__':main()
