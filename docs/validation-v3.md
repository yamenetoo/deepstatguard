# 0.3.0 validation record

- Local full suite: 49 passed, 1 skipped (real TensorFlow runtime unavailable). Eight new monitor tests cover drift/missingness, persistence/duplicate prevention, risk gate and spending, rollback, calibration/operational limits, regression, unlabeled predictions and configuration consistency.
- Synthetic demo: 12 windows, 1,000 observations each; window 4 lacks labels; deliberate shift in windows 7–12. Zero alerts in windows 1–6, six alerts per shifted window. Both error and service failure risks above limits in shifted windows. See archived [JSON](evidence/production_monitor.json) and [HTML](evidence/production_monitor.html).
- Repeated-look simulation: 20,000 independent Monte Carlo repetitions, 30 windows, three endpoints, 300 independent units per endpoint; true adverse-event probability .101 vs limit .10; nominal family alpha .05. At least one erroneous within-limit decision in 32.84% of repetitions using repeated fixed-family two-sided intervals; 1.445% using summable alpha allocation. This is a scenario-specific demonstration, not a power comparison or operational benchmark.
- Wheel built and imported. Prior version outputs and validation records are retained as historical artifacts.
- No real cloud, GPU, TensorFlow, hosted notebook, streaming, distributed or load test was performed.
