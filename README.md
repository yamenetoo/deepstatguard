<div align="center">

<img src="assets/logo.png" alt="DeepStatGuard — neural network, statistics and monitoring shield" width="260">

# DeepStatGuard

### From data to defensible scientific evidence

**Statistical auditing, mathematical diagnostics, and anytime risk monitoring for machine learning researchers.**

[![Tests](https://github.com/yamenetoo/deepstatguard/actions/workflows/tests.yml/badge.svg)](https://github.com/yamenetoo/deepstatguard/actions/workflows/tests.yml) [![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE) ![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white) ![Stage](https://img.shields.io/badge/stage-alpha-orange) ![Version](https://img.shields.io/badge/version-0.5.0-0d9488) ![PyTorch](https://img.shields.io/badge/PyTorch-adapter-EE4C2C?logo=pytorch&logoColor=white)

[Quickstart](#start-here) · [Examples](#installation-and-first-reproducible-audit) · [Mathematics](#mathematical-foundations) · [Evidence](#evidence-and-reproducibility-dashboard) · [Comparisons](#comparison-with-related-software) · [Colab](docs/colab.md) · [العربية](#العربية)

</div>

DeepStatGuard is a research-oriented Python toolkit for non-specialists. It links development-data planning, predictive evaluation, statistical assumptions, simultaneous risk decisions, uncertainty and reproducible reporting. It is alpha research software. Install from source; no PyPI release is claimed. Google Colab support is provided as an upload-and-run notebook, not as a Google partnership or endorsement.

## Contents

- [Why DeepStatGuard?](#why-deepstatguard)
- [Start here](#start-here)
- [Current release and workflow](#new-in-05--weighted-start-monitoring-and-mathematical-diagnostics)
- [Complete beginner's guide](#complete-beginners-guide)
- [Installation and eight examples](#installation-and-first-reproducible-audit)
- [Mathematical foundations](#mathematical-foundations)
- [Evidence and reproducibility](#evidence-and-reproducibility-dashboard)
- [Comparison and research contribution](#comparison-with-related-software)
- [Production and Google integration](#production-integration-and-google-ecosystem)
- [API and documentation](#api-and-documentation-directory)
- [FAQ](#common-questions)
- [References](#selected-scientific-references)
- [Citation and contribution](#cite-and-contribute)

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


## Complete beginner's guide

### What is the problem?

Researchers in medicine, engineering, economics, education and the natural sciences often need to use machine learning without specializing in it. A model can achieve an impressive score and still be evaluated with the wrong sampling unit, a reused test set, an unsuitable baseline, an optimistic threshold or an unrecognized distribution shift.

DeepStatGuard is intended to help researchers ask the right questions **before making scientific claims**. It is not an automated peer reviewer, a replacement for a statistician, or a framework for training arbitrary neural architectures.

| Research question | Start with | What you obtain |
|---|---|---|
| Which models should I compare? | ResearchAdvisor | Development-only baseline scores and design recommendations |
| Are my evaluation data suspicious? | Auditor | Overlap and data-quality diagnostics |
| Is the observed error acceptable? | risk_envelope | Simultaneous bounds and four-way decisions |
| How much evaluation data do I need? | test_size_for_risk, risk_certification_power | Zero-event sample size and marginal power |
| Are my predicted probabilities meaningful? | probability_metrics | Calibration and probability scores |
| How uncertain are individual predictions? | SplitConformalRegressor / Classifier | Marginal prediction intervals or sets |
| Have learned representations collapsed? | embedding_geometry, linear_cka | Spectrum and representation similarity |
| What does local parameter geometry look like? | empirical_ntk, empirical_fisher, hessian_spectrum | Kernel and curvature diagnostics |
| Are two multivariate distributions different? | mmd_permutation_test | Fixed-look permutation evidence, if exchangeable |
| Are deployed outcomes deteriorating? | ProductionMonitor, AnytimeMonitor, ChangeMonitor | Operational diagnostics and separate sequential evidence |

### A practical decision checklist

1. Define the scientific question, outcome, prediction horizon, population and unit of observation.
2. Keep the final test set separate from preprocessing decisions, feature selection, hyperparameter selection and model selection.
3. Choose a simple baseline as well as a neural model. Do not assume deeper networks are inherently better.
4. Prespecify primary metrics, risk limits, comparison families and any subgroup analysis.
5. Check whether sampling, independence or exchangeability assumptions are reasonable for the target estimand.
6. Freeze the model and evaluate. Report effect sizes, uncertainty, limitations and inconclusive findings.
7. Monitor the deployed model under a separate, documented protocol. Do not reuse evaluation data as new evidence.

## Installation and first reproducible audit

The core package runs on Python 3.10+ and uses NumPy, SciPy, pandas and scikit-learn. PyTorch, TensorFlow, JAX and Google Cloud clients are optional.

~~~bash
git clone https://github.com/yamenetoo/deepstatguard.git
cd deepstatguard
python -m venv .venv

# Linux/macOS:
source .venv/bin/activate
# Windows PowerShell (instead):
# .\.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
python -m pip install -e ".[test]"
python -m pytest -q
~~~

Install directly from GitHub if you do not need the example scripts:

~~~bash
python -m pip install "deepstatguard @ git+https://github.com/yamenetoo/deepstatguard.git"
~~~

The main branch can change. For reproducing the v0.5.0 source snapshot, use the [verified release commit](https://github.com/yamenetoo/deepstatguard/commit/c4ae7370a9bb587164273d0ae21586db7e441068):

~~~bash
python -m pip install "deepstatguard @ git+https://github.com/yamenetoo/deepstatguard.git@c4ae7370a9bb587164273d0ae21586db7e441068"
~~~

Optional extras (from a local clone): install with pip using ".[torch]", ".[jax]", ".[tensorflow]", ".[cloud]" or a combination such as ".[test,torch,jax]". A GPU is not required for the core package.

### Example 1 — evaluate predictions without training a model

This example is deliberately small and synthetic. No independence claim is made, so inference stays disabled by default.

~~~python
from deepstatguard import Auditor

y_true = [0, 1, 0, 1, 1, 0, 1, 0]
y_pred = [0, 1, 0, 0, 1, 0, 1, 1]

audit = Auditor(y_test=y_true, y_pred=y_pred).run()
print(audit.to_dict()["metrics"])
audit.report("audit.html")
audit.report("audit.json", format="json")
~~~

Accuracy is 6/8 = 0.75. This is a descriptive result, not a population guarantee.

### Example 2 — a complete development-to-test workflow

~~~python
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression
from deepstatguard import Auditor

X, y = load_iris(return_X_y=True)
X_dev, X_test, y_dev, y_test = train_test_split(
    X, y, test_size=0.4, random_state=42, stratify=y
)

model = make_pipeline(
    StandardScaler(),
    MLPClassifier(hidden_layer_sizes=(16, 8), solver="lbfgs",
                  max_iter=1000, random_state=42),
).fit(X_dev, y_dev)

baseline = make_pipeline(
    StandardScaler(), LogisticRegression(max_iter=1000)
).fit(X_dev, y_dev)

result = Auditor(
    model=model, X_train=X_dev, y_train=y_dev,
    X_test=X_test, y_test=y_test,
    baselines={"logistic": baseline.predict(X_test)},
    design="unknown", test_untouched=True,
).run()
result.report("iris_audit.html")
~~~

This is an educational example using a stratified split of a fixed dataset; it deliberately does not assert IID sampling. See the [complete Iris script](examples/iris_audit.py) and [recorded report](docs/evidence/iris_audit.html).

### Example 3 — probability evaluation

~~~python
from deepstatguard import probability_metrics

y = [0, 1, 1, 0]
p = [[0.8, 0.2], [0.2, 0.8], [0.4, 0.6], [0.7, 0.3]]
print(probability_metrics(y, p, classes=[0, 1]))
~~~

Probability columns must follow the supplied class order. Accuracy alone does not measure calibration; high-confidence mistakes can be important even when accuracy is high.

### Example 4 — simultaneous risk and evaluation sample planning

The following synthetic Bernoulli example assumes that the two endpoints were fixed before generating IID evaluation observations.

~~~python
import numpy as np
from deepstatguard import (
    risk_envelope, test_size_for_risk, risk_certification_power,
)

rng = np.random.default_rng(42)
events = {
    "prediction error": (rng.binomial(1, .06, 500), .10),
    "service failure": (rng.binomial(1, .01, 500), .03),
}
result = risk_envelope(
    events, alpha=.05, design="iid", test_untouched=True,
)
for endpoint in result["endpoints"]:
    print(endpoint["endpoint"], endpoint["status"],
          endpoint["lower"], endpoint["upper"])

print("Zero-event minimum:", test_size_for_risk(.05, family_size=10))
print("Marginal power:", risk_certification_power(
    500, true_risk=.03, max_risk=.05, family_size=2
))
~~~

In real studies, declaring assumptions is the user's responsibility. The sample-size function is **not** a neural-network training sample-size formula. The power function concerns one endpoint, not the probability of passing an entire family.

### Example 5 — uncertainty quantification

~~~python
import numpy as np
from deepstatguard import SplitConformalRegressor

rng = np.random.default_rng(8)
# Synthetic held-out calibration predictions and outcomes.
pred_cal = rng.normal(size=200)
y_cal = pred_cal + rng.normal(scale=.5, size=200)
interval = SplitConformalRegressor().fit(y_cal, pred_cal, alpha=.1)
print(interval.predict([0., 1., 2.]))
~~~

The split conformal method provides marginal coverage under exchangeability of calibration and new scores, with the predictive rule fixed before calibration. It does not guarantee coverage separately for every individual or subgroup.

### Example 6 — test a multivariate distribution shift

~~~python
import numpy as np
from deepstatguard import multivariate_shift, mmd_permutation_test

rng = np.random.default_rng(10)
reference = rng.multivariate_normal([0, 0], [[1,.8],[.8,1]], size=100)
current = rng.multivariate_normal([0, 0], [[1,-.8],[-.8,1]], size=100)
print(multivariate_shift(reference, current))
print(mmd_permutation_test(
    reference, current, permutations=499, seed=10, exchangeable=True
))
~~~

The marginals are the same in this example, but their dependence structure differs. Exchangeability refers to the null sampling protocol. This is one prespecified look, not a recurring drift alarm with a lifetime guarantee.

### Example 7 — mathematical diagnostics and JAX

~~~python
import numpy as np
from deepstatguard import (
    matrix_geometry, embedding_geometry, linear_cka,
    empirical_ntk, empirical_fisher, hessian_spectrum,
)

W = np.array([[1., 2.], [2., 4.], [0., 1.]])
print(matrix_geometry(W))
print(embedding_geometry(W))
print(linear_cka(W, 2 * W))
print(empirical_ntk(W))          # Here W represents a scalar Jacobian
print(empirical_fisher(W))       # Here W represents score gradients
print(hessian_spectrum([[2., 0.], [0., -1.]]))
~~~

The interpretation of each matrix matters; a parameter Jacobian is not automatically a log-likelihood score gradient.

~~~python
import jax.numpy as jnp
from deepstatguard import jax_scalar_jacobian, empirical_ntk

def f(params, x):
    return jnp.dot(params, x)

J = jax_scalar_jacobian(
    f, jnp.array([.5, .8]), jnp.array([[1., 2.], [3., 4.]])
)
print(empirical_ntk(J))
~~~

For a PyTorch model, put all modules in evaluation mode and use torch_scalar_jacobian with a scalar output per sample. Dense Jacobian, kernel and Hessian routines have size caps; they are not intended to materialize the full curvature of a billion-parameter model.

### Example 8 — continuous surveillance with a durable journal

~~~python
import tempfile
from pathlib import Path
import numpy as np
from deepstatguard import ChangeMonitor

rng = np.random.default_rng(7)
with tempfile.TemporaryDirectory() as work:
    db = Path(work) / "risk.sqlite"
    with ChangeMonitor(.10, database=db, stream_id="demo",
                       direction="up", alpha=.05) as monitor:
        print(monitor.update("baseline", rng.binomial(1, .10, 800),
                             assumptions_confirmed=True))

    # Reopen the same stream and retain the evidence budget and state.
    with ChangeMonitor(.10, database=db, stream_id="demo",
                       direction="up", alpha=.05) as monitor:
        print(monitor.update("new-batch", rng.binomial(1, .20, 600),
                             assumptions_confirmed=True))
~~~

A temporary database is used here solely for a fresh simulation. A deployed model needs a durable protected journal. Do not reset a production journal, replay observations under a different batch ID or combine independently allocated alpha budgets without an explicit family plan.

## Mathematical foundations

The package connects standard mathematical and statistical methods to a documented research protocol. Individual methods retain their original assumptions and estimands.

### Fixed-family simultaneous risk envelope (SRE)

For fixed endpoints with IID Bernoulli evaluation units, let $p_j$ be risk, $K_j$ the adverse-event count, $n_j$ the sample size, and $\tau_j$ the prespecified acceptable risk. Use Clopper–Pearson tails at $\delta=\alpha/(2m)$. By a union bound,

$
\Pr\left(\bigcap_{j=1}^{m}\{L_j\le p_j\le U_j\}\right)\ge 1-\alpha.
$

| Decision | Criterion |
|---|---|
| Within limit | Upper bound at or below the prespecified limit |
| Above limit | Lower bound above the limit |
| Inconclusive | Interval overlaps the limit |
| Not assessed | Assumptions not confirmed or no endpoint observations |

The family need not be independent across endpoints. The within-endpoint binomial assumptions must hold. The bounds are conservative; an inconclusive result is not a failure of the algorithm or evidence that the risks are equal.

For zero observed events, the upper limit is $1-\delta^{1/n}$, so the minimum evaluation sample size is

$
n_{\min}=\left\lceil\frac{\log(\alpha/(2m))}{\log(1-\tau)}\right\rceil.
$

### Repeated-window risk evidence (LSRE)

For prespecified eligible windows, the summable allocation

$
\alpha_t=\frac{\alpha}{t(t+1)},\qquad \sum_{t=1}^{\infty}\alpha_t=\alpha
$

controls the probability of any incorrect interval over the assessed family of windows and endpoints via the union bound. It does not justify treating repeated or dependent individual observations as IID inside a window.

### Anytime confidence sequences

For adapted bounded outcomes $X_t\in[0,1]$, define $\bar\mu_n=n^{-1}\sum_{t=1}^n\mathbb E[X_t\mid\mathcal F_{t-1}]$. The implemented normal-mixture Hoeffding radius is

$
r_n=\frac{\sqrt{(n/4+\rho)\log((n/4+\rho)/(\rho\alpha^2))}}{n}.
$

With the appropriate fixed allocation of alpha, the sequence $[\bar X_n-r_n,\bar X_n+r_n]\cap[0,1]$ covers the running average conditional mean simultaneously over time with probability at least $1-\alpha$. This is not a confidence sequence for the instantaneous risk after a change.

### Weighted-start e-process

For upward surveillance of the null $\mathbb E[X_t\mid\mathcal F_{t-1}]\le\tau$ for all $t$, a fixed admissible nonnegative betting fraction yields a nonnegative supermartingale. Mix over fixed bets and starting times using $w_s=1/(s(s+1))$:

$
R_{n,\lambda}=(R_{n-1,\lambda}+w_n)(1+\lambda(X_n-\tau)),
\qquad E_n=\frac{1}{n+1}+\frac1K\sum_{\lambda}R_{n,\lambda}.
$

Ville's inequality bounds the probability of ever crossing $1/\alpha$ under the stream-wide null. The recurrence takes O(K) state and work per observation. Downward surveillance uses the corresponding negative bets and reversed null. A crossing does not locate the exact change point.

### Independent-cluster mean risk

For independent prespecified clusters with bounded cluster-average losses $Z_g\in[0,1]$, the equal-cluster-weight mean has the Hoeffding radius

$
r_G=\sqrt{\frac{\log(2/\alpha)}{2G}}.
$

Within-cluster observations may be dependent. This targets the average expected cluster mean, not the individual-weighted risk.

### Multiplicity with e-values

For a fixed family of valid e-values, sort them decreasingly and choose the largest $k$ with $e_{(k)}\ge m/(\alpha k)$. Reject the first $k$. e-BH controls FDR under arbitrary dependence of the valid e-values. This is not online FDR across repeated looks; running maxima are not in general valid e-values.

### Representation and optimization geometry

| Quantity | Definition and interpretation |
|---|---|
| Spectral norm | Largest singular value; local matrix amplification |
| Frobenius norm | Square root of the sum of squared singular values |
| Stable rank | Squared Frobenius norm divided by squared spectral norm |
| Effective rank | Exponential entropy of normalized singular values |
| Participation ratio | Squared sum of variance-spectrum values divided by sum of their squares |
| Linear CKA | Squared Frobenius norm of the cross-product of centered embeddings, normalized by self-product norms |
| Empirical NTK | $JJ^\top$, where J is the scalar-output parameter Jacobian |
| Observed score outer-product mean | $G^\top G/n$, with score gradient rows G |
| Hessian spectrum | Eigenvalues of a supplied symmetric Hessian; negative curvature is local |

The score outer-product matrix is not necessarily the expected Fisher information or the Hessian. These diagnostics are not causal explanations, architecture selection tests or generalization bounds.

See the full [mathematical foundations](docs/methods.md), [risk and geometry methods](docs/methods-v2.md), [sequential methods](docs/anytime.md) and [v0.5 derivations and assumptions](docs/validation-v5.md).

## Evidence and reproducibility dashboard

The tables below summarize archived simulations, not newly executed benchmarks for this README. All comparisons are between statistical procedures, not between competing software packages.

### Change surveillance · v0.5

| Method | Null: any alarm | Change: detection conditional on no pre-alarm | Median delay among detections |
|---|---:|---:|---:|
| All-history e-process | 3.30% | 94.21% | 340 observations |
| Weighted-start e-process | 2.25% | 99.08% | 257 observations |

Two scenarios with 2,000 paths each, alpha=.05 per method, 800 pre-change Bernoulli(.10) observations followed by 600 Bernoulli(.10 or .20) observations. The weighted-start approach reduced median delay by approximately 24.4% in this scenario, conditional on detection.

~~~mermaid
xychart-beta
    title "Median post-change delay among detections"
    x-axis ["All history", "Weighted start"]
    y-axis "Observations" 0 --> 400
    bar [340, 257]
~~~

[Simulation source](examples/simulate_change.py) · [Raw JSON](docs/evidence/change_simulation.json) · [Validation protocol](docs/validation-v5.md)

### Anytime risk · v0.4

| Procedure | Boundary-null crossing | Persistent alternative crossing |
|---|---:|---:|
| Repeated pointwise tests | 80.62% | 100% |
| Alpha spending | 3.48% | 79.67% |
| Mixture e-process | 0.91% | 100% |
| Normal-mixture confidence sequence | 0 observed | 100% |

10,000 paths per scenario, 40 windows of 100 observations, risk limit .10, alternative .15, standalone alpha=.05 per procedure, crossings checked at window ends. Zero observed crossings does not establish zero true false-alarm probability. The methods have different detection targets and conservatism.

[Simulation source](examples/simulate_anytime.py) · [Raw JSON](docs/evidence/anytime_simulation.json) · [Validation protocol](docs/validation-v4.md)

### Browse the recorded scientific outputs

| Experiment | Read the report | Reproduce |
|---|---|---|
| Iris classification | [HTML](docs/evidence/iris_audit.html) | [Python](examples/iris_audit.py) |
| Synthetic classification | [HTML](docs/evidence/classification_audit.html) | [Python](examples/classification_audit.py) |
| Synthetic regression | [HTML](docs/evidence/regression_audit.html) | [Python](examples/regression_audit.py) |
| PyTorch neural network | [HTML](docs/evidence/torch_audit.html) | [Python](examples/torch_audit.py) |
| Development-data advisor | [JSON](docs/evidence/advisor.json) | [Python](examples/advisor_demo.py) |
| Conformal coverage | [JSON](docs/evidence/conformal_validation.json) | [Python](examples/conformal_validation.py) |
| Simultaneous risk | [JSON](docs/evidence/risk_simulation.json) | [Python](examples/simulate_risk.py) |
| Family-wise testing | [JSON](docs/evidence/fwer_simulation.json) | [Python](examples/simulate_fwer.py) |
| Production monitoring | [HTML](docs/evidence/production_monitor.html) | [Python](examples/production_monitor.py) |
| Repeated-look monitoring | [JSON](docs/evidence/monitoring_simulation.json) | [Python](examples/simulate_monitoring.py) |

GitHub renders HTML files as source in its file viewer. Open a local copy in a browser to view the interactive-free HTML report. Archived outputs may originate from earlier versions.

## Comparison with related software

DeepStatGuard is designed to complement mature research and production tools, not to replace their entire ecosystems.

| Project | Established focus | Where DeepStatGuard aims to add value |
|---|---|---|
| [scikit-learn](https://scikit-learn.org/) | Models, preprocessing, cross-validation, metrics | Connect baseline evaluation to assumption-aware statistical conclusions |
| [Deepchecks](https://github.com/deepchecks/deepchecks) | Data and model validation, diagnostic checks | Explicit prespecified risk tolerances, simultaneous decisions and sequential evidence |
| [Evidently](https://github.com/evidentlyai/evidently) | Evaluation, drift, monitoring and observability | Research-study design and lifetime statistical evidence alongside local monitoring |
| [MAPIE](https://github.com/scikit-learn-contrib/MAPIE) | Conformal prediction and risk control | Broader research workflow with basic split conformal, network geometry and monitoring |
| [Prometheus](https://prometheus.io/) / [Grafana](https://grafana.com/) | Operational metrics, dashboards and alerts | Export monitoring summaries; keep inferential evidence distinct from operational alerts |

The comparison is based on the documented project scope, not an exhaustive audit of every API or proof that equivalent functions are absent. MAPIE has substantial overlap in risk control, and Evidently and Deepchecks have more established monitoring infrastructure. See [positioning and planned benchmarks](docs/positioning.md).

### What is distinctive — and what is not

The candidate software contribution is an integrated, assumption-aware **research-to-production evidence protocol**:

- Separate descriptive checks from statistical evidence.
- Require explicit confirmation of the design and preserve inconclusive outcomes.
- Link fixed-family risk limits to evaluation sample planning and power.
- Combine local network geometry with a statistical audit rather than treating a large accuracy value as proof of trustworthiness.
- Persist sequential evidence and first threshold crossings across restarts.

Clopper–Pearson intervals, Bonferroni/Holm, split conformal, MMD, NTK, e-BH, confidence sequences and e-process constructions are established methods. The project does not claim their invention. Independent usability experiments, matched competitor benchmarks and a literature review are required before asserting scientific novelty or superiority.

## Production integration and Google ecosystem

~~~mermaid
flowchart LR
    A["Research notebook / external training"] --> B["Frozen model / external serving"]
    B --> C["Batch predictions and outcomes"]
    D["BigQuery client / Vertex response"] --> C
    C --> E["ProductionMonitor"]
    C --> F["AnytimeMonitor / ChangeMonitor"]
    E --> G["SQLite history"]
    F --> G
    E --> H["Prometheus text exporter"]
    H --> I["External Grafana dashboard"]
    G --> J["Local HTML / JSON reports"]
~~~

| Component | Availability |
|---|---|
| Core Python | Implemented and tested |
| PyTorch | CPU-tested adapter and scalar Jacobian |
| JAX | CPU-tested scalar Jacobian |
| TensorFlow/Keras | Adapter; optional CI job available |
| Google Colab | Notebook prepared; hosted runtime not independently verified |
| BigQuery and Vertex AI | Client-side adapters, mock-tested; user-managed credentials and infrastructure |
| Prometheus | Textfile export, not a hosted metric service |
| Grafana | Integration recipes, not a bundled dashboard server |
| Distributed training / monitoring | Not implemented |
| Cloud Run / Kubernetes deployment | Not implemented |
| GPU performance validation | Not established |

[Open notebook in Colab](https://colab.research.google.com/github/yamenetoo/deepstatguard/blob/main/examples/Google_Colab_Quickstart.ipynb) · [Installation instructions](docs/colab.md) · [Cloud adapters and exporter](docs/integrations.md)

The notebook may ask for a locally built wheel. Build one with python -m pip wheel . --no-deps -w dist in a local clone. Google Cloud usage is optional. This independent open-source project is not affiliated with, endorsed by or maintained by Google.

## API and documentation directory

| Guide | Purpose |
|---|---|
| [API reference](docs/api.md) | Core classes and functions |
| [Mathematical methods](docs/methods.md) | Fixed-sample statistics and assumptions |
| [Extended methods](docs/methods-v2.md) | Risk decisions, calibration, conformal and geometry |
| [Production monitoring](docs/monitoring.md) | Batch metrics and persistent risk protocol |
| [Anytime inference](docs/anytime.md) | Confidence sequences and e-processes |
| [Advanced diagnostics and change surveillance](docs/validation-v5.md) | v0.5 methodology and evaluation |
| [Integration guide](docs/integrations.md) | Google Cloud clients and Prometheus/Grafana |
| [Scientific positioning](docs/positioning.md) | Related tools and proposed research questions |
| [Evidence archive](docs/evidence/README.md) | Reproducible outputs |
| [Release guide](docs/releasing.md) | Build and publication workflow |

## Common questions

**Does DeepStatGuard train a deep learning model for me?** Not as a general training framework. ResearchAdvisor compares exploratory baselines and suggests configurations; use your preferred training framework for the final model.

**Can it prove that my model has no data leakage?** No. It screens observable indicators such as overlap and IDs. Leakage through data collection, clinical workflows, time or target-derived features can remain undetectable.

**Can I use a high accuracy score as evidence of superiority?** No. Prespecify comparisons, use aligned independent test units when appropriate, report effect magnitude and account for multiplicity and selection.

**Why are results inconclusive?** The data may not provide enough evidence relative to the limit and family error budget. Do not loosen a limit after inspecting results or repeatedly test the same holdout.

**Can I use clustered or longitudinal data?** Exploratory grouped/chronological splits and a separate independent-cluster bounded-mean interval are provided. General time-series, repeated-measures and causal inference are not supported by the fixed-sample audit.

**Can I monitor without labels?** Yes, distribution and operational metrics can be examined when labels are missing. True predictive accuracy, error and calibration require outcomes.

**Does a statistical alert identify a root cause or future safety?** No. Investigate shifts, sampling and service changes separately. Sequential evidence pertains to the documented historical null or cumulative estimand.

**Can I use it for clinical or high-stakes certification?** Not as a certification system. External validation, domain expertise, regulatory review and appropriate study design remain necessary.

## Development priorities

The following are proposed research directions, not implemented features: adaptive and dependence-aware sequential risk allocation; matched comparisons with existing risk-control methods; large-scale curvature approximations; independent benchmarks; hosted cloud and GPU validation; distributed evidence storage; and structured novice usability studies.

Contributions that add a reproducible test, clarify a statistical assumption, document an unsupported scenario, or improve beginner accessibility are particularly valuable.

## Selected scientific references

- Clopper & Pearson (1934), exact binomial confidence limits. [DOI](https://doi.org/10.1093/biomet/26.4.404).
- Holm (1979), sequentially rejective multiple testing. [JSTOR](https://www.jstor.org/stable/4615733).
- Hoeffding (1963), probability inequalities for sums of bounded random variables. [DOI](https://doi.org/10.1080/01621459.1963.10500830).
- Gretton et al. (2012), A Kernel Two-Sample Test. [JMLR](https://jmlr.org/papers/v13/gretton12a.html).
- Jacot et al. (2018), Neural Tangent Kernel. [arXiv](https://arxiv.org/abs/1806.07572).
- Kornblith et al. (2019), Similarity of Neural Network Representations Revisited. [PMLR](https://proceedings.mlr.press/v97/kornblith19a.html).
- Howard et al. (2021), Time-uniform, nonparametric, nonasymptotic confidence sequences. [DOI](https://doi.org/10.1214/20-AOS1991).
- Wang & Ramdas (2022), False discovery rate control with e-values. [arXiv](https://arxiv.org/abs/2009.02824).
- Shin, Ramdas & Rinaldo (2024), e-detectors for change detection. [Journal](https://nejsds.nestat.org/journal/NEJSDS/article/59/info).

These references describe underlying techniques and are not publications of DeepStatGuard.

## العربية

حزمة بحثية لمساعدة الباحثين غير المتخصصين على تخطيط التجارب، مقارنة النماذج، فحص البيانات، تقدير عدم اليقين، واتخاذ قرارات إحصائية مشروطة بصحة تصميم الدراسة. ابدأ بمثال Colab أو التقارير المرفقة. لا تعني المؤشرات أو نجاح الاختبارات البرمجية أن النموذج صالح علمياً لجميع التطبيقات.

**خطوات العمل:** حدد السؤال العلمي ووحدة المعاينة، افصل بيانات التطوير عن الاختبار النهائي، قارن نموذجاً بسيطاً بالشبكة العصبية، حدد حدود المخاطر مسبقاً، ثم استخرج التقرير. بعد النشر يمكنك مراقبة الانجراف والأداء والأدلة الإحصائية عبر الزمن. لا تفعل الاستدلال إلا بعد التحقق من الشروط، ولا تعيد ضبط سجل الأدلة لتحصل على نتيجة مرغوبة.

ابدأ بتثبيت المكتبة من GitHub، ثم شغّل مثال Iris من مجلد examples. راجع قسم الأمثلة أعلاه لمعرفة طرق تحليل البيانات والاحتمالات والمخاطر والمصفوفات وJAX والمراقبة. جميع المقارنات العلمية الحالية محدودة بسيناريوهاتها، ولا تدعي المكتبة تفوقاً عاماً أو تعاوناً رسمياً مع Google.

## Status and scope

Alpha v0.5.0. No automatic guarantee of sample adequacy, architecture optimality, absence of leakage or scientific correctness. General time-series final inference, live Colab/GPU validation, image segmentation/detection, LLM evaluation, distributed training and distributed production infrastructure are not implemented/validated in this release. MIT license. No Google affiliation is claimed.


## Cite and contribute

Use [CITATION.cff](CITATION.cff) for software citation metadata. No DOI or peer-reviewed paper is claimed. See [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md) and [CHANGELOG.md](CHANGELOG.md). If this project helps your research, a star or reproducible issue is welcome.

Maintained for the [yamenetoo research portfolio](https://github.com/yamenetoo). The repository is distributed under the [MIT license](LICENSE); see the citation file for author metadata.
