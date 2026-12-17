# Local execution record

Tested in the development container with Python 3.13.5, NumPy 2.3.5, SciPy 1.17.0, scikit-learn 1.8.0, pandas 2.2.3 and PyTorch 2.10.0+cpu.

- `python -m pytest -q`: 20 passed. One expected scikit-learn warning for a single observed class.
- Iris MLP educational example: test accuracy 0.916667 (60 observations; descriptive because the design does not establish IID sampling).
- Independent synthetic regression example: test MAE 0.230854 (400 observations).
- Independent synthetic classification example: test accuracy 0.778333 (600 observations); one or more MLP training runs reached the iteration cap and emitted a convergence warning. These are illustrative trained models, not optimized benchmarks.
- Complete-null simulation: 1,000 replications; 100 test observations, five comparisons; raw empirical FWER 0.120, Holm FWER 0.025. Monte Carlo Wilson intervals are included in `docs/evidence/fwer_simulation.json`.
- Pure Python wheel built successfully. No claim is made that the GitHub Actions matrix, all Python versions, GPU hardware, or the notebook have been tested. Full independent research validation is outstanding.

Generated HTML and JSON outputs are included in the source ZIP. See `validation.md` for future research tests.
