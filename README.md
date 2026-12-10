# The Economics of AI Delegation

Under what conditions does delegating software engineering tasks to AI agents become economically optimal?

Cumulative research project through Phase 4. Includes data preparation, exploratory analysis, logistic regression with task-clustered inference, grouped predictive validation, and expected-cost delegation analysis. Results are conditional estimates, not causal or production ROI claims.

## Reproduce

Download the METR archive from https://github.com/METR/eval-analysis-public and keep it outside the repository. From the project root, run:

```sh
python -m pip install -r requirements.txt
python build_dataset.py /path/to/eval-analysis-public-main.zip --output data/initial
python analyze.py /path/to/eval-analysis-public-main.zip --output results
python model.py /path/to/eval-analysis-public-main.zip --output results
python economic.py /path/to/eval-analysis-public-main.zip --output results
```

Replace the archive path with your local path. Raw and generated run-level data are not distributed. See the individual methodology notes in `docs/` and `data_dictionary.md`. The existing exploratory notebook is included unchanged.

## Report

`report/report.pdf` and `report/report.tex` are the cumulative report through Phase 4. The original proposal is included separately. Compile the LaTeX source with pdfLaTeX. Phase 5 (robustness), Phase 6 (decision engine), and final report revisions are not yet complete.

## Updating GitHub

Copy the contents of this directory into the existing repository working tree, keeping its `.git` directory and any personal changes. Review the diff before committing. The unified requirements and README replace the phase-specific versions, which are preserved in `docs/` (README notes). All previous published result files are retained.
