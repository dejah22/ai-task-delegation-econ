# Economics of AI Delegation — Phase 2

Source: METR/eval-analysis-public, archive commit 52cb829c7a2efb2d659285c4b1768d191d97f8d2, Time Horizon 1.0. Keep the original ZIP locally; raw and processed runs are not redistributed here.

## Reproduce
From this directory, using Python 3:
```sh
python -m pip install -r requirements.txt
python clean_data.py /path/to/eval-analysis-public-main.zip
python analyze.py /path/to/eval-analysis-public-main.zip
```
On Windows replace the path with your actual ZIP path in quotes. The notebook reads the generated aggregate tables and figures; run the commands first. The outputs in results/ were generated from the supplied archive.

## Sample and findings
41,629 raw runs, 793 human runs excluded, 40,836 AI runs, 170 tasks, 33 model labels. No duplicate run IDs. Primary sample is a provisional family-name classification (nine families, 54 tasks, 13,654 runs); it includes IT operations and short routing/file selection tasks, not only code implementation. See family_audit.csv and clean_data.py for exact rules. Validate labels before final modeling. Broad sample is a comparison, not a pure SWE sample.

Primary success rate is 89.61%, broad 63.95%. These are run-weighted descriptive rates, not causal effects or matched model comparisons. Primary sample is dominated by sub-minute tasks (11,868 runs, 46 tasks). Only one task is above four hours, so the apparent 4.37% success rate there cannot establish a general complexity effect. Human time proxies difficulty. Model comparisons may reflect different task coverage. Repeated runs require task-level clustering and task-level held-out validation later.

Zero generation costs: 4,588 broad and 1,001 primary; retain for reliability but exclude from positive-cost comparisons. No missing or negative generation costs among AI runs. Positive-cost sample selection may bias comparisons. Cost per success = total recorded positive generation cost / successful runs within that same subset; undefined if no successes. This is not total delegation cost, since verification and fallback are omitted. Human costs are benchmark estimates, not firm expenditure. No causal claims or optimal delegation conclusions yet.
