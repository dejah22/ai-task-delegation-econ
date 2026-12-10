# Phase 3: Econometric modeling
Run `python model.py /path/to/eval-analysis-public-main.zip --output results`.
Install dependencies with `pip install -r requirements.txt`.
Unweighted binomial GLMs use task-clustered covariance. Five-fold GroupKFold holds out entire tasks; predictive models use L2 regularization (C=1), training-fold scaling and one-hot encoding with unknown categories ignored. These are distinct from inferential GLMs. Large family coefficients suggest possible quasi-separation; do not interpret individual family estimates as reliable. Model 2 is the provisional primary prediction specification based on pooled held-out Brier score; independent validation remains necessary. No raw records redistributed.
