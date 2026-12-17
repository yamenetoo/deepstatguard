# Validation record · 0.2.0

Local Python 3.13 environment: 41 passed, 1 skipped (real TensorFlow integration, dependency unavailable). PyTorch CPU test and actual MLP example passed. Keras adapter protocol tested using a mock. No actual TensorFlow, GPU or hosted Colab test.

## Recorded simulations
- Risk envelope: 20,000 repetitions, ten independent endpoints, n=200 per endpoint, true risk .101 versus acceptable .10. Family probability of at least one false within-limit declaration: empirical point estimate 99.97%; pointwise 95% exact CP interval 13.735%; simultaneous 95% CP intervals 1.185%. Joint interval coverage 96.89%. Results are for this narrow boundary scenario; the point-estimate rule has no inferential error control. The comparison is not against competing packages and says nothing about relative power away from the boundary.
- Split conformal: 2,000 repetitions, n=99 calibration samples, Student t(4) residuals, frozen zero predictor. Nominal 90% coverage, observed 90.35%, mean width 4.34934. Marginal coverage simulation only.
- PyTorch CPU educational breast-cancer dataset: 169/171 correct, accuracy 98.83%. Not a clinical validation. No hyperparameter search against the final test in the script. Dataset IID declaration is illustrative, not verified independently.
- Iris development CV: logistic balanced accuracy 95.33%, dummy 33.33%. Descriptive overlapping folds, not a statistical superiority claim.
- Original synthetic MLP example: 77.83% accuracy, optimizer convergence warning at max iterations. Iris audit: 91.67%. Synthetic regression MAE: 0.23085.

Recorded JSON and HTML are included. Re-run examples using commands in README. Existing v0.1 documents `api.md`, `methods.md`, `validation.md`, `test-results.md` are historical; prefer README and v2 notes where changed.

Known limits: final inference only IID; exact row screening cannot rule out feature engineering leakage; no external model comparison benchmark; no universal architecture/sample-size guarantee. Bounds and bootstrap intervals cover different estimands and are not a single combined multiplicity family. Dataset shift and geometry are descriptive.

The 0.2.0 wheel was built and installed locally, then the suite was rerun (41 passed, 1 skipped). The full Google_Colab_Quickstart notebook executed locally with the installed wheel and optional CPU PyTorch; hosted Colab-specific upload/download and GPU remain untested.
