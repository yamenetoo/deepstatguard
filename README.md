<div align="center">

<img src="assets/logo.png" alt="DeepStatGuard — neural network, statistics and monitoring shield" width="230">

# DeepStatGuard

### From data to defensible scientific evidence

**Statistical auditing, mathematical diagnostics, and anytime risk monitoring for machine learning researchers.**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white) ![Stage](https://img.shields.io/badge/stage-alpha-orange) ![Version](https://img.shields.io/badge/version-0.5.0-0d9488) ![PyTorch](https://img.shields.io/badge/PyTorch-adapter-EE4C2C?logo=pytorch&logoColor=white)

[Quickstart](#start-here) · [Colab](docs/colab.md) · [Mathematics](docs/anytime.md) · [Research positioning](docs/positioning.md) · [Contributing](CONTRIBUTING.md) · [العربية](#العربية)

</div>

DeepStatGuard is a research-oriented Python toolkit for non-specialists. It links development-data planning, predictive evaluation, statistical assumptions, simultaneous risk decisions, uncertainty and reproducible reporting. It is alpha research software. Install from source; no PyPI release is claimed. Google Colab support is provided as an upload-and-run notebook, not as a Google partnership or endorsement.

## Why DeepStatGuard?

A high accuracy score does not establish that a model is scientifically trustworthy. DeepStatGuard helps researchers distinguish descriptive diagnostics from inferential claims, decide when evidence is insufficient, and monitor risk over time without silently resetting an error budget.

| Stage | Capabilities |
|---|---|
| Study design | Development-only baseline comparison, evaluation precision and risk-based sample planning |
| Model audit | Data overlap screening, classification/regression metrics, probability calibration, paired comparisons |
| Mathematical diagnostics | Singular spectrum, stable/effective rank, linear CKA, distribution distances |
| Risk inference | Simultaneous exact binomial intervals, conformal prediction, explicit inconclusive decisions |
| Production | Batch drift, performance, latency and persistent monitoring history |
| Anytime evidence | Bounded-risk confidence sequences and mixture e-processes |
| Integration | PyTorch, Keras adapter, Colab notebook, BigQuery/Vertex adapters, Prometheus export |

```mermaid
flowchart TD
  A[Research question and development data] --> B[Study design and baselines]
  B --> C[Frozen model and independent evaluation]
  C --> D[Diagnostics and mathematical metrics]
  D --> E{Inference assumptions justified?}
  E -->|Yes| F[Simultaneous risk and uncertainty]
  E -->|No| G[Descriptive findings and limitations]
  F --> H[Research report]
  G --> H
  H --> I[External model deployment]
  I --> J[Batch monitoring and anytime evidence]
```

## Start here

Clone the public GitHub repository, or extract the source archive. Install from its root:

```bash
python -m pip install .
python examples/iris_audit.py
```

Or install the supplied wheel. Use `.[test,torch]` for tests and PyTorch; `.[tensorflow]` for optional TensorFlow. See [Colab instructions](docs/colab.md), [mathematical methods](docs/methods-v2.md), [competitor comparison](docs/positioning.md), and [latest validation](docs/validation-v5.md).

## New in 0.5 · Weighted-start monitoring and mathematical diagnostics

- **ChangeMonitor:** persistent weighted-start e-process for one bounded endpoint and direction, with a lifetime false-alarm guarantee under the conditional-mean null.
- **Additional inference:** e-BH for fixed families of valid e-values, independent-cluster bounded-risk intervals, exchangeability-gated MMD permutation test.
- **Neural geometry:** empirical NTK, observed score outer-product spectrum, symmetric Hessian spectrum, scalar Jacobians for JAX and PyTorch.
- **Evidence:** [methodology and validation](docs/validation-v5.md), [simulation code](examples/simulate_change.py), [Monte Carlo results](docs/evidence/change_simulation.json).

```python
from deepstatguard import ChangeMonitor
with ChangeMonitor(.1, database="change.sqlite", stream_id="model-v1") as monitor:
    report = monitor.update("batch-1", [0, 0, 1, 0], assumptions_confirmed=True)
    print(report["ever_alarm"])
```

Only confirm assumptions when justified. Allocate alpha across separate monitors; do not reset or replay streams. The new statistical tools are established methods, not a novel theorem.

## Previous release: 0.4 · Anytime statistical evidence and integrations

- Persistent `AnytimeMonitor`: bounded-risk normal-mixture confidence sequences and two directional mixture e-processes, with joint family error control and explicit assumptions. Targets running average conditional risk, **not instantaneous safety**.
- `multivariate_shift`: sliced Wasserstein, biased RBF MMD², covariance and correlation shift; `subgroup_risk`: simultaneous fixed subgroup error intervals; `slo_summary`: latency tail/exceedance and service reliability.
- Prometheus textfile exporter (atomic snapshots), Google BigQuery bounded query adapter and Vertex response extraction. Cloud adapters are mock-tested, not cloud-deployed. Grafana query recipes are documented.
- Reproducible 30,000-path Monte Carlo study (10,000 paths per scenario) with false alert, detection and delay metrics.

```python
from deepstatguard import AnytimeMonitor
with AnytimeMonitor({"error": .10}, database="anytime.sqlite", stream_id="model-v1") as monitor:
    result = monitor.update("batch-001", {"error": [0, 0, 1, 0]}, assumptions_confirmed=True)
    print(result["endpoints"])
```

Only confirm assumptions if the ordered bounded outcome stream follows the documented protocol. A historical e-process rejection is not an instantaneous risk estimate. See [theory](docs/anytime.md), [cloud/export recipes](docs/integrations.md), [validation](docs/validation-v4.md) and [positioning](docs/positioning.md).

## New in 0.3 · Production monitoring

```python
from deepstatguard import ProductionMonitor

with ProductionMonitor(X_reference, model_id="model-v1", database="monitor.sqlite",
                       risk_limits={"error": 0.10}, enable_inference=True,
                       metric_limits={"accuracy": ("min", 0.90)}) as monitor:
    batch = monitor.update("2026-12-17", X_live, y_true=y_live, y_pred=pred_live,
                           iid_untouched=True)  # only when justified
    monitor.report("monitor.html")
```

Monitor numeric and categorical drift, missingness, predictions, labeled performance/calibration, latency, service failures and prespecified binary risks. An append-only SQLite journal preserves the look counter across restarts; repeated batch IDs and changed configurations are rejected. Fixed operational thresholds are descriptive, not statistical guarantees. Inference is off by default. See [production monitoring methods and limitations](docs/monitoring.md), [demo](examples/production_monitor.py) and [repeated-look simulation](examples/simulate_monitoring.py).

## 1 · Plan the study before training

```python
from deepstatguard import ResearchAdvisor
advisor = ResearchAdvisor('development.csv', 'target', task='classification', design='iid')
print(advisor.analyze())
print(advisor.recommend_models())
print(advisor.design_experiment())
print(advisor.compare_models(folds=5))
```

The development dataset must not include the final test set. Numeric-only baseline comparison uses fold-local imputation and scaling, then dummy, linear, forest and small MLP models. Grouped and chronological splits are supported with explicit design information. These are exploratory CV scores, not independent samples for significance tests. Exclude identifiers, target-derived features and any predictors unavailable at deployment. The model/architecture/loss/optimizer recommendations are heuristics, not an optimal architecture search.

## 2 · Audit a frozen model

```python
from deepstatguard import Auditor
result = Auditor(model=model, X_train=X_train, y_train=y_train,
                 X_test=X_test, y_test=y_test,
                 design='iid', test_untouched=True,
                 baselines={'linear': linear_predictions},
                 risk_limits={'error': 0.10},
                 confidence_thresholds=[0.5, 0.7, 0.9],
                 selective_max_risk=0.10).run()
result.report('audit.html')
result.report('audit.json', format='json')
```

Declare `iid` and `test_untouched=True` **only** when justified. Defaults disable inferential claims. Thresholds, risk limits, baselines and endpoints must be fixed before seeing test outcomes. The example uses an argmax classification rule; if your operational decisions use custom thresholds, audit decisions separately without probability calibration in `Auditor`.

Use a fitted sklearn-style estimator, `TorchAdapter(model, classes=[0,1], output='logits')`, `KerasAdapter(model, classes=[0,1], output='probabilities')`, or precomputed arrays. Torch was tested on CPU; Keras adapter protocol was tested with a mock but actual TensorFlow was unavailable in the build environment. Single-input/output classification and single-output regression only.

```bash
deepstatguard predictions.csv --target y_true --prediction y_pred --baseline baseline --output audit.html
```

## 3 · Simultaneous evidence decisions

```python
from deepstatguard import risk_envelope, test_size_for_risk
# Independent test units within each fixed endpoint; examples are hypothetical.
result = risk_envelope({'overall error': (error_indicators, .10),
                        'prespecified subgroup': (subgroup_errors, .15)},
                       design='iid', test_untouched=True)
print(result['endpoints'])
print(test_size_for_risk(.05, family_size=10))
```

Four outcomes: `within_limit`, `above_limit`, `inconclusive`, `not_assessed`. A favorable empirical error is not sufficient evidence. Simultaneous exact binomial bounds control the probability of any incorrect interval in the fixed family by Bonferroni, conditional on the assumptions. This is a conservative application of established statistics, not a new theorem or an unconditional certification system.

## 4 · Mathematical and statistical toolbox

| Module | Functions / metrics |
|---|---|
| `extended` | MCC, Cohen kappa, macro precision/recall, weighted F1, sensitivity, specificity, PPV, NPV, FPR, FNR, Youden J; MSE, median/max/p90 absolute error, SMAPE, nonzero MAPE, Pearson/Spearman, explained variance; one-vs-rest AUC/AP, Brier, entropy, ECE/MCE |
| `statistics` | Wilson CI, percentile bootstrap, exact McNemar, exact sign test, Holm-adjusted p-values, test accuracy precision planning |
| `evidence` | Clopper–Pearson simultaneous risk envelope, selective risk vs coverage, abstention on insufficient evidence |
| `design` | Zero-event sample-size planning, exact marginal certification power, simultaneous bounded paired-loss Hoeffding intervals |
| `data`, `drift` | Split overlap, IDs/groups/time, missingness, duplicate rows, KS distance, Wasserstein, energy distance, Jensen–Shannon, PSI, standardized mean difference |
| `conformal` | Split absolute-residual regression intervals, LAC classification sets; marginal exchangeability-based coverage |
| `geometry` | Singular values, spectral/Frobenius norms, numerical/stable/effective rank, condition number, participation ratio, variance spectrum, linear CKA |
| `advisor` | Development-data study planning, fold-local numeric baselines and empirical learning curves |
| `diagnostics` | Seed variability, train/test performance gaps and training-history diagnostics |
| `reproducibility` | Environment version snapshot and file SHA-256 |
| `report` | Self-contained HTML, JSON and Markdown audit output |

Standalone statistical routines require the caller to establish assumptions. In particular conformal calibration data must be separate from training and final evaluation; no conditional coverage claim. Drift and geometry are descriptive, not proofs of causation or network validity.

## 5 · Reproduce the evidence

```bash
python -m pip install -e '.[test,torch]'
python -m pytest -q
python examples/simulate_risk.py
python examples/conformal_validation.py
python examples/advisor_demo.py
python examples/torch_audit.py
python examples/simulate_anytime.py
python examples/anytime_demo.py
```

Recorded results (archived examples; new runs write to ignored `outputs/`): [risk simulation](docs/evidence/risk_simulation.json), [conformal coverage](docs/evidence/conformal_validation.json), [PyTorch audit](docs/evidence/torch_audit.html), [development advisor](docs/evidence/advisor.json). See [anytime simulation results](docs/evidence/anytime_simulation.json), [production demo](docs/evidence/production_monitor.html) and [validation notes](docs/validation-v4.md) for caveats and test counts. These are educational/simulation experiments; the package does not claim clinical validity or superiority over competitor libraries.

## Research positioning

The proposed distinctive contribution is the **assumption-aware evidence workflow**: distinguish descriptive results from inferential claims; use a predeclared simultaneous risk family; expose inconclusive decisions rather than force a pass/fail; connect those decisions to evaluation sample-size planning. The individual statistical techniques are established. The comparison with Deepchecks, Evidently, scikit-learn and MAPIE is feature-based and non-exhaustive. No head-to-head software benchmark or literature-based uniqueness proof is claimed.

## العربية

حزمة بحثية لمساعدة الباحثين غير المتخصصين على تخطيط التجارب، مقارنة النماذج، فحص البيانات، تقدير عدم اليقين، واتخاذ قرارات إحصائية مشروطة بصحة تصميم الدراسة. ابدأ بمثال Colab أو التقارير المرفقة. لا تعني المؤشرات أو نجاح الاختبارات البرمجية أن النموذج صالح علمياً لجميع التطبيقات.

## Status and scope

Alpha v0.5.0. No automatic guarantee of sample adequacy, architecture optimality, absence of leakage or scientific correctness. General time-series final inference, live Colab/GPU validation, image segmentation/detection, LLM evaluation, distributed training and distributed production infrastructure are not implemented/validated in this release. MIT license. No Google affiliation is claimed.


## Cite and contribute

Use [CITATION.cff](CITATION.cff) for software citation metadata. No DOI or peer-reviewed paper is claimed. See [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md) and [CHANGELOG.md](CHANGELOG.md). If this project helps your research, a star or reproducible issue is welcome.

Maintained for the [yamenetoo research portfolio](https://github.com/yamenetoo). The proposed MIT license and author metadata should be reviewed by the owner before public release.
