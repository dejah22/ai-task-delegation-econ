# The Economics of Optimal Task Allocation Between Humans and AI Agents Under Cost, Complexity, and Uncertainty

Research question: Under what conditions does delegating software engineering tasks to AI agents become economically optimal?

Primary source: [METR evaluation analysis](https://github.com/METR/eval-analysis-public), Time Horizon v1.0. This preliminary pipeline excludes human runs and retains all benchmark task categories; a software-engineering restriction is future work.

## Reproduce

Download the METR repository ZIP, then run:

```sh
python -m pip install -r requirements.txt
python build_dataset.py eval-analysis-public-main.zip
```

The script generates run-level data and descriptive statistics in `results/`. The supplied CSV summaries are unweighted run-level statistics. Do not interpret zero recorded generation costs as free execution. Human costs are estimates; verification and failure losses are not observed directly. Repeated task evaluations require appropriate statistical treatment. No causal or optimal-delegation estimates have been produced yet.

The original raw data and generated run-level CSV are excluded from this package.
