# Validation 0.4.0

Local pytest: 69 passed, 1 skipped (TensorFlow absent). Google cloud clients were mocked; no cloud deployment, GPU, Grafana or live Prometheus test.

Monte Carlo: 10,000 independent paths per scenario, 40 windows × 100 IID Bernoulli units, threshold 0.10, alpha 0.05 per standalone method, seed 204. Checkpoint crossings only; joint family budget in package is different.

| Scenario | Repeated pointwise | Alpha spending | Mixture e-process | Normal mixture CS |
|---|---:|---:|---:|---:|
| boundary_null | 80.62% | 3.48% | 0.91% | 0.00% |
| safe_null | 5.81% | 0.05% | 0.00% | 0.00% |
| persistent_alternative | 100.00% | 79.67% | 100.00% | 100.00% |

Under persistent p=.15, median first window among crossing paths: 2, 2, 4, 10 respectively. The repeated test is not a valid lifetime comparator. Alpha spending here uses separate windows, while cumulative methods target the persistent conditional mean null; for changes they can answer different questions. Zero observed crossings is not proof of zero probability. MC standard errors and conditional detection delays are in the JSON. No package-to-package runtime or power superiority established.

Reproduce: `python examples/simulate_anytime.py` and `python examples/anytime_demo.py` from package root.
