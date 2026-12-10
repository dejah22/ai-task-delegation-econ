"""Build reproducible analytical samples from METR Time Horizon 1.0."""
import argparse
from pathlib import Path
import zipfile
import numpy as np
import pandas as pd

# Conservative family-name classification; not independently validated task labels.
FAMILIES = {'acdc_bug','debug_small_libs','make_web_server','sadservers','code_completion','file_selection','alert_triage','request_routing','tree_traversal_kernel'}

def load(archive):
    with zipfile.ZipFile(archive) as z:
        name = next(n for n in z.namelist() if n.endswith('time-horizon-1-0/data/raw/runs.jsonl'))
        d = pd.read_json(z.open(name), lines=True)
    assert d.run_id.is_unique
    d = d.loc[d.model.ne('human')].copy()
    d['primary_sample'] = d.task_family.isin(FAMILIES)
    d['valid_reliability'] = d.score_binarized.isin([0,1]) & d.human_minutes.gt(0) & d.alias.notna() & d.task_id.notna()
    d['valid_cost'] = d.valid_reliability & d.generation_cost.gt(0) & d.human_cost.gt(0) & np.isfinite(d.generation_cost) & np.isfinite(d.human_cost)
    d['log_human_minutes'] = np.log(d.human_minutes.where(d.human_minutes.gt(0)))
    d['duration_bin'] = pd.cut(d.human_minutes,[0,1,10,60,240,np.inf],labels=['<1 min','1–10 min','10–60 min','1–4 h','>4 h'],include_lowest=True)
    return d

def main():
    p=argparse.ArgumentParser(); p.add_argument('archive'); p.add_argument('--output',default='data/processed'); a=p.parse_args()
    out=Path(a.output); out.mkdir(parents=True,exist_ok=True)
    d=load(a.archive); d.to_csv(out/'all_ai_runs.csv',index=False); d[d.primary_sample].to_csv(out/'primary_runs.csv',index=False)
    print(d.groupby('primary_sample').size())
if __name__=='__main__': main()
