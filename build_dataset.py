import argparse
from pathlib import Path
import zipfile
import pandas as pd

p = argparse.ArgumentParser()
p.add_argument('archive', help='METR eval-analysis-public repository ZIP')
p.add_argument('--output', default='results')
a = p.parse_args()
out = Path(a.output)
out.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(a.archive) as z:
    name = next(n for n in z.namelist() if n.endswith('time-horizon-1-0/data/raw/runs.jsonl'))
    data = pd.read_json(z.open(name), lines=True)
data = data.loc[data['model'].ne('human')].copy()
cols = ['human_minutes', 'human_cost', 'generation_cost', 'score_binarized']
data[cols].describe().T.to_csv(out / 'descriptive_statistics.csv')
data.groupby('task_source', dropna=False).agg(runs=('task_id','size'), tasks=('task_id','nunique')).to_csv(out / 'task_sources.csv')
data.to_csv(out / 'evaluation_runs.csv', index=False)
print(f'{len(data)} runs; {data.task_id.nunique()} tasks; {data.alias.nunique()} model labels')
