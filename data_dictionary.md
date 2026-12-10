# Data dictionary
Source fields are interpreted from the supplied METR records; monetary cost accounting and zero-cost semantics need further documentation review.

| Field | Meaning |
|---|---|
| run_id | Unique evaluation identifier |
| task_id | Benchmark task identifier; clustering unit |
| task_family / task_source | Benchmark grouping / source |
| alias / model | Display model label / underlying model identifier |
| score_binarized | Binary benchmark success (0/1) |
| score_cont | Continuous benchmark score |
| human_minutes | Estimated human task duration, minutes |
| human_cost | Estimated human execution cost, dollars |
| generation_cost | Recorded AI generation cost, dollars; zero is not assumed free |
| primary_sample | Provisional family-name inclusion flag |
| valid_reliability | Binary score, positive human duration, nonmissing alias and task ID |
| valid_cost | Valid reliability plus finite positive AI and human costs |
| log_human_minutes | Natural logarithm of human duration |
| duration_bin | Human duration intervals (0,1], (1,10], (10,60], (60,240], (240,infinity); first label is shorthand |

Other source fields are preserved unchanged in locally generated CSVs. No imputation or winsorization. Human evaluations excluded by model == human. All statistics are unweighted by run unless explicitly noted. Verification costs and undetected losses are not observed.
