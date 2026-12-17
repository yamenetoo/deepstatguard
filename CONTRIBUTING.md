# Contributing to DeepStatGuard

Contributions to statistical validity, reproducible experiments, accessibility, and software reliability are welcome.

## Local development

```bash
python -m venv .venv
# Activate the environment (Windows: .venv\Scripts\Activate.ps1)
python -m pip install -e '.[test]'
python -m pytest -q
```

Optional: install `.[test,torch]` or `.[test,tensorflow]` for backend-specific tests. Use only synthetic or appropriately licensed public data in tests. Report Python/dependency versions, a reproducible script and expected/observed results. Never include credentials or confidential research data.

For statistical changes, state the estimand, assumptions, null hypothesis, error guarantee, limitations, and a reproducible validation scenario. Include tests for invalid input and missing assumptions. Distinguish algorithm novelty from implementation and do not claim empirical superiority without comparable benchmarks. Keep existing APIs compatible where feasible; document changes in the changelog.

Open an issue or submit a pull request with focused changes. Please be respectful and constructive.
