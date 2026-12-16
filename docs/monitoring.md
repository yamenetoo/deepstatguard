# ProductionMonitor (0.3.0)

## Purpose and scope
A framework-independent local batch monitor for tabular features, predictions and operational measurements. The caller collects data and schedules calls. It does not host models, serve HTTP requests, collect telemetry automatically, join delayed labels, send alerts to external services, or implement a distributed monitoring backend. It is an alpha research component, not a production SLA guarantee.

## Usage

```python
from deepstatguard import ProductionMonitor
with ProductionMonitor(reference, model_id='model-v1', database='monitor.sqlite',
        risk_limits={'error': .10, 'service_failure': .02},
        enable_inference=True, metric_limits={'latency_p95_ms': ('max', 200)}) as monitor:
    result = monitor.update('window-001', current, y_pred=pred,
        y_true=truth, latency_ms=latency, service_errors=failures,
        risk_events={'service_failure': failures}, iid_untouched=True)
    monitor.report('monitor.html')
    monitor.report('monitor.json')
```

Provide the same reference and configuration when reopening a journal. Use unique aggregate window IDs, not individual IDs. Each successful append advances the look counter, even if labels are absent. An invalid or duplicate append rolls back. SQLite transactions serialize separate connections; the Python instance is not intended for concurrent threads. No raw feature rows or labels are persisted, but aggregates and category names may still contain sensitive information; secure the journal and reference yourself. Reference fingerprint is for consistency checking, not an anonymization or cryptographic data provenance guarantee. Use a single journal per declared statistical family. Do not restart or discard a journal to reset error spending. The library cannot detect overlapping observations, selectively missing labels, or multiple journals.

## Descriptive signals
- Numeric KS distance: sup_x |F_ref(x) - F_live(x)|; Wasserstein distance in original units. Missing/nonfinite values counted separately. No KS p-value or false alarm claim.
- Categorical Jensen–Shannon distance (base 2), total variation, unseen category fraction. Categorical inputs must be strings/booleans; explicitly encode other types. Numeric/categorical schema mismatch rejects the batch. Monitor thresholds are engineering choices, not statistical critical values. Small valid samples are marked insufficient. Univariate drift can miss joint changes and cannot establish concept drift or causality.
- Prediction distribution (classification), mean prediction (regression), mean confidence and predictive entropy when probabilities are supplied. To compare prediction drift against a fixed reference, explicitly include prediction scores as numeric monitoring features in both datasets. Probability-based metrics require argmax decisions.
- Labeled accuracy, balanced accuracy, F1, MCC, class-specific metrics; regression MAE, RMSE, bias, R² and extended metrics; labeled ECE, Brier and log loss. No labels means no performance estimate. No automatic delayed-label join; submit a separately prespecified labeled look. Each update uses aligned vectors with at least two observations when labels are present.
- Latency mean, P50/P95/P99 and service error rate. Set min/max descriptive limits per supported metric. These are sample summaries, not SLA certification.

## Lifetime simultaneous risk envelope
For a fixed family of m Bernoulli adverse-event risks, allocate alpha_t = alpha/[t(t+1)] at committed look t. The two tails of every endpoint receive alpha_t/(2m). Exact Clopper–Pearson bounds yield per-look simultaneous coverage by the union bound. Since sum_{t>=1} 1/[t(t+1)] = 1, the probability of at least one false directional risk decision over all looks is at most alpha, under the following conditions: the model, risk family, limits, sampling plan and rule for assessing endpoints are predeclared; each assessed look contains fixed-size independent identically distributed Bernoulli units for each endpoint, with valid marginal or conditional binomial coverage; and no outcome-dependent within-look stopping, selection, or label availability invalidates the binomial model. Cross-endpoint or cross-look independence is not required by the union bound itself. Risks may differ by look if coverage holds for the respective look-specific risk. No guarantee about future risks follows from a past decision. If data are clustered, dependent, selected or adaptively stopped, use descriptive mode. The code cannot establish these assumptions. Enable inference globally and attest `iid_untouched=True` per valid look; default is off. Missing endpoints stay not assessed and do not release their allocation. `within_limit` means upper bound <= limit, `above_limit` means lower bound > limit, otherwise `inconclusive`. This is not a confidence sequence over continuously reused observations, not a new statistical theorem, and does not provide controlled false alarms for drift or operational alerts. Power decreases as the allocation shrinks over time.

## Validation and integration
Run `python examples/production_monitor.py` and `python examples/simulate_monitoring.py` after installation. Use a scheduler or service to call `update` on finalized windows, consume returned JSON and route alerts. Deployments should add authentication, retention, access controls, secure data ingress, operational metrics exporters, and reliability/load tests. No real cloud, GPU, Kubernetes, Vertex AI or Prometheus deployment was performed. Simulation is synthetic, not a competitor benchmark.
