# The Economics of AI Delegation

**Optimal Task Allocation Between Humans and AI Agents Under Cost, Complexity, and Uncertainty**

An empirical econometrics research project for STAT 5200 that combines AI benchmark evaluations, logistic regression, out-of-sample prediction, and economic decision theory to study the allocation of software engineering tasks between humans and AI agents.

## Research question

**Under what conditions does delegating software engineering tasks to AI agents become economically optimal?**

Technical capability alone does not establish economic value. An inexpensive AI agent may still be an inefficient choice if its output requires extensive verification or if failures require costly human intervention. This project estimates task success probabilities and incorporates them into an expected-cost framework to identify when AI delegation is preferable to direct human execution and which available model offers the greatest expected savings.

## Data and sample construction

The analysis uses [METR's public evaluation analysis repository](https://github.com/METR/eval-analysis-public), Time Horizon v1.0, archive commit `52cb829c7a2efb2d659285c4b1768d191d97f8d2`. The original archive contains 41,629 evaluations, including 793 human runs. Human runs are excluded from the AI analytical samples; there are no duplicate run IDs.

| Statistic | Primary sample | Broad comparison |
|---|---:|---:|
| AI evaluation runs | 13,654 | 40,836 |
| Distinct tasks | 54 | 170 |
| Task families | 9 | 50 |
| Model labels | 33 | 33 |
| Observed success rate | 89.61% | 63.95% |
| Mean human completion time (minutes) | 21.45 | 85.08 |
| Zero recorded generation costs | 1,001 | 4,588 |
| Positive-cost runs | 12,653 | 36,248 |

The primary sample uses a provisional task-family classification covering software development, IT operations and related technical tasks, including short routing and file-selection tasks. It is not exclusively code implementation. The broad sample retains all AI benchmark categories and serves as a comparison rather than a pure software engineering sample. Exact classification rules are in `clean_data.py` and `results/family_audit.csv`.

The primary sample is concentrated in sub-minute tasks (11,868 runs across 46 tasks); only one task exceeds four hours. Human completion time is a proxy for difficulty, not a direct measure of complexity. Descriptive success rates are unweighted across runs and may reflect differences in task coverage.

Zero recorded generation costs are retained for reliability estimation but excluded from monetary comparisons; they are not assumed to represent free execution. No AI runs have missing or negative generation costs. Positive-cost selection may introduce bias. Human costs are benchmark estimates rather than observed firm expenditures. See [data_dictionary.md](data_dictionary.md) for variable definitions.

## Econometric methodology

The binary outcome indicates successful task completion. Three unweighted binomial generalized linear models with a logit link are estimated for each sample:

1. Log human completion time.
2. Log human completion time and AI model indicators.
3. Log human completion time, AI model indicators and task-family indicators.

The full specification is

$$
\Pr(Y_{imr}=1)=\Lambda(\alpha+\beta\log T_i+\gamma_m+\delta_{f(i)}).
$$

Here, $T_i$ is estimated human completion time, $\gamma_m$ denotes model effects, $\delta_{f(i)}$ denotes task-family effects, and $\Lambda$ is the logistic CDF. Standard errors are clustered by task to account for repeated evaluations. The estimates describe conditional associations, not causal effects.

For prediction, separate L2-regularized logistic models (C = 1) use five-fold GroupKFold cross-validation, holding out entire tasks. Scaling and one-hot encoding are fitted within training folds; unseen categories are ignored. These predictive models are distinct from the unpenalized inferential regressions.

## Economic decision framework

Under risk neutrality, perfect failure detection and full human fallback after failure, expected delegation cost is

$$
E[C_D]=C_A+C_V+(1-p)C_H,
$$

where $C_A$ is AI execution cost, $C_V$ is verification cost, $C_H$ is estimated human execution cost, and $p$ is predicted AI success probability.

Expected savings relative to human execution are

$$
S=pC_H-C_A-C_V.
$$

Delegation is strictly preferable when $S>0$, equivalently when

$$
p>\frac{C_A+C_V}{C_H}.
$$

The maximum break-even verification cost is $pC_H-C_A$. Among available AI models, the model with the largest positive expected savings is preferred; otherwise, direct human execution is chosen.

The monetary analysis uses held-out success predictions from the model-controlled regularized specification in both samples. Costs are averaged over positive-cost runs within observed task–model pairs (1,593 primary and 4,763 broad). The main comparison weights pairs equally; best-model comparisons weight tasks equally. Verification costs are scenario assumptions expressed as fractions of estimated human cost, not observed expenditures.

## Empirical findings

### Reliability and task duration

| Sample | Duration only | + Model effects | + Family effects |
|---|---:|---:|---:|
| Primary | -0.510 (0.071) | -0.769 (0.092) | -2.768 (1.126) |
| Broad | -0.618 (0.027) | -0.949 (0.063) | -0.983 (0.189) |

Entries are log-duration coefficients with task-clustered standard errors in parentheses. All six coefficients are negative and statistically significant at the 5% level under the fitted asymptotic inference. In the primary model-controlled specification, doubling human task duration is associated with approximately 41.3% lower odds of AI success, holding model constant. Large family coefficients suggest possible quasi-separation.

![Primary sample success by duration](results/primary_duration.png)

### Predictive validation

| Sample | Specification | ROC-AUC | Brier score |
|---|---|---:|---:|
| Primary | Duration | 0.835 | 0.0629 |
| Primary | Duration + model | 0.947 | 0.0480 |
| Primary | Duration + model + family | 0.935 | 0.0581 |
| Broad | Duration | 0.883 | 0.1299 |
| Broad | Duration + model | 0.938 | 0.0967 |
| Broad | Duration + model + family | 0.954 | 0.0795 |

The duration-plus-model specification is provisionally selected for primary economic analysis based on pooled held-out Brier score. Independent validation and calibration checks remain necessary.

### Economic value of delegation

| Verification cost / human cost | Primary: preferable pairs | Primary: predicted savings | Broad: preferable pairs | Broad: predicted savings |
|---|---:|---:|---:|---:|
| 0% | 99.44% | 18.77% | 95.09% | 11.82% |
| 10% | 98.05% | 10.67% | 82.39% | 5.97% |
| 25% | 95.54% | 5.09% | 71.32% | 2.66% |
| 50% | 90.71% | 1.44% | 60.55% | 0.80% |
| 100% | 0% | 0% | 0% | 0% |

Savings are aggregate predicted savings relative to the corresponding human-cost baseline, with human execution selected when predicted savings are nonpositive. High delegation frequency need not translate into large monetary savings. At 25% verification cost, 95.54% of primary pairs favor delegation, but aggregate predicted savings are only 5.09%.

In the primary best-model scenario at 50% verification cost, predicted savings are 4.63%, whereas substituting empirical success frequencies yields -1.47%. This illustrates the economic consequences of prediction error. These are retrospective cost-informed comparisons: execution cost means use target-task records, and observed-success accounting is counterfactual rather than realized ROI.

## Repository structure

```text
.
├── README.md
├── requirements.txt
├── .gitignore
├── build_dataset.py             # Initial extraction and descriptive summaries
├── clean_data.py                # Sample construction and eligibility rules
├── analyze.py                   # Exploratory statistics and figures
├── model.py                     # Regression and grouped predictive validation
├── economic.py                  # Delegation and model-selection scenarios
├── exploratory_analysis.ipynb  # Review generated tables and figures
├── data_dictionary.md
├── descriptive_statistics.csv
├── task_sources.csv
├── results/                    # Aggregate tables and figures
└── report/
    ├── proposal.pdf
    ├── report.pdf
    └── report.tex
```

The [research report](report/report.pdf) contains the detailed academic write-up; its [LaTeX source](report/report.tex) is maintained alongside the analysis.

## Reproduce the analysis

Use Python 3 and download the METR archive at the commit specified above. Keep the ZIP locally without extracting it. From the repository root, install dependencies and run the complete workflow:

```sh
python -m pip install -r requirements.txt
python build_dataset.py "eval-analysis-public-main.zip"
python clean_data.py "eval-analysis-public-main.zip"
python analyze.py "eval-analysis-public-main.zip"
python model.py "eval-analysis-public-main.zip" --output results
python economic.py "eval-analysis-public-main.zip" --output results
```

Replace the quoted archive path with its actual location (including on Windows). The initial extraction writes to `results/`, cleaning writes run-level files to `data/processed/`, and subsequent scripts read the archive and produce their own outputs in `results/`. To inspect the exploratory notebook after generating the results, run `jupyter notebook exploratory_analysis.ipynb`.

Key outputs:

| Output | Contents |
|---|---|
| `results/sample_audit.csv`, `family_audit.csv` | Sample composition and classification audit |
| `results/*_duration.csv`, `*_models.csv`, `*_costs.csv` | Descriptive reliability and costs |
| `results/*_task_repeats.csv` | Repeated evaluation structure |
| `results/regression_summary.csv`, `*_coefficients.csv` | Regression estimates and inference |
| `results/validation.csv` | Held-out predictive metrics |
| `results/policy_summary.csv` | Economic outcomes across verification scenarios |
| `results/duration_policy.csv`, `model_policy.csv` | Delegation by duration and model |
| `results/audit.csv` | Economic sample audit |

Cost per success in the descriptive tables is total positive recorded generation cost divided by successful runs in that same subset; it is undefined when there are no successes and excludes verification and fallback. Raw data, processed run-level files and locally generated pair-level records are excluded from distribution. Review `.gitignore` before committing generated outputs.

## Limitations and ongoing research

- Benchmark success does not establish production reliability or causal productivity effects.
- The provisional software engineering classification and concentration in short tasks limit external validity; model coverage also differs across tasks.
- Human execution costs are estimates, and zero-cost exclusions may affect monetary results.
- Verification costs and undetected failure losses are not directly observed. The baseline assumes perfect detection and risk neutrality.
- Economic model selection uses target-task cost records, so it is not a validated prospective policy. Cross-validation used for specification selection is not an independent final test.
- Conditional economic uncertainty intervals are reported below; full refitting uncertainty remains unestimated. Family-controlled regressions may exhibit quasi-separation.

The project includes data preparation, econometric modeling, economic optimization, robustness analysis and a decision engine. Nested validation is reported below; full refitting uncertainty and external validation remain outstanding.

## Data attribution

METR, [eval-analysis-public](https://github.com/METR/eval-analysis-public), Time Horizon v1.0. The upstream benchmark data are not bundled with this repository.

## Robustness and uncertainty

Run `python robustness.py /path/to/eval-analysis-public-main.zip --output results` after installing the existing dependencies. The script evaluates 216 scenarios across samples, duration restrictions, verification costs, detection probabilities, losses and probability haircuts. It predicts positive generation cost using training-task-only ridge log-cost regression with residual smearing. The available model set remains retrospective.

At 25% verification and perfect detection, primary predicted savings are 13.76%, versus 7.70% observed-success/cost accounting. At 90% detection and loss twice human cost, accounting falls to 5.74%. Conditional task bootstrap intervals (2,000 draws) are respectively [-9.10%, 74.81%] and [-18.86%, 74.79%]. Neither establishes positive aggregate savings. These intervals hold the fitted policy fixed. Broad cost predictions are poorly calibrated (mean $13.28 versus $4.38 observed); primary pair MAE is $1.60. The probability haircut is a scenario, not a confidence bound. Nested validation is reported below; full refitting uncertainty remains outstanding.

New aggregate outputs: `results/robustness_scenarios.csv`, `results/calibration.csv`, `results/cost_validation.csv`, and `results/conditional_bootstrap.csv`. The cumulative report is updated in `report/`.


## Decision engine

`decision_engine.py` fits the same model-controlled logistic and ridge log-cost specifications used in the robustness analysis, using all eligible training records in the selected sample. It compares user-selected historical model labels (or all labels with positive-cost training data by default) with human execution. It excludes candidates outside their observed positive-cost duration range from selection, and chooses human execution if no eligible candidate has strictly positive expected savings. The range check is not a measure of uncertainty or task similarity.

```sh
python decision_engine.py "eval-analysis-public-main.zip" --minutes 30 --human-cost 75 --verification-cost 18.75 --detection 0.9 --loss 375 --margin 0.1 --output results/decision_example.csv
python -m unittest -v test_decision_engine
```

Costs are dollars; detection and margin are fractions between zero and one. `--loss` is the total conditional undetected-failure loss in dollars, not a multiplier. `--sample broad` selects the comparison sample; `--models` accepts quoted benchmark model labels. The margin is a scenario adjustment, not a confidence bound. The output reports raw and adjusted probabilities, expected costs, savings, break-even probability, maximum verification cost and duration support. Thresholds outside [0,1] are retained to indicate economic infeasibility or dominance; zero failure cost has no probability threshold.

The illustrative run selects Claude 3.7 Sonnet, with predicted success 81.60%, adjusted success 71.60%, estimated AI cost $0.51 and total expected cost $49.08 versus $75 human execution. The example is not an independent test or a current model ranking. The application does not execute tasks, query live prices, or estimate verification and failure losses. Five unit tests cover the economic formula, imperfect detection, probability adjustment, zero failure cost and invalid inputs. The historical pipeline has now been rerun and checked against saved outputs.

## Final validation and reproducibility

Run `python final_validation.py "eval-analysis-public-main.zip" --output results` to reproduce nested five-outer/four-inner task-grouped validation. Inner Brier score selects the reliability specification; outer training tasks alone determine reliability, cost and duration support. Primary Brier/AUC are 0.0612/0.9295; broad 0.0795/0.9539. At 25% verification, the support-restricted primary policy yields 7.69% observed-success accounting savings with perfect detection, 5.74% with 90% detection and loss twice human cost, and -0.94% with 90% detection and loss five times human cost. These are counterfactual benchmark accounting estimates, not realized profits. Equal-task average percentage savings differ markedly from the ratio of total savings to total human costs. Model availability remains retrospective. Earlier conditional bootstrap intervals do not quantify uncertainty for this nested policy.

Outputs: `results/nested_metrics.csv`, `results/nested_folds.csv`, `results/nested_policy.csv`. All six historical analytical scripts were rerun; 27 saved aggregate CSV tables and the decision example matched within numerical tolerance (relative 1e-6, absolute 1e-8). All five unit tests passed. The notebook was not independently executed. The report is in `report/report.pdf` and `report/report.tex`; compile from `report/` with `pdflatex report.tex` twice. Confirm the intended GitHub URL and add your name before submission.
