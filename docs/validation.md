# Validation plan for future scientific publication

This version implements established methods rather than claiming a new theorem. A publication should separately establish novelty and validate operating characteristics.

| Study | Design | Outputs |
|---|---|---|
| Null error control | Correlated baseline predictions with equal error probabilities; 3–20 comparisons, n=50–1000 | Empirical FWER, Monte Carlo uncertainty, raw-vs-Holm comparison |
| Power | Vary discordant outcomes and true performance differences | Power, effect estimates, interval widths |
| Interval coverage | Bernoulli and continuous loss distributions, skew and heavy tails | Coverage and width by n |
| Leakage screens | Known shared IDs, groups, exact repeats, temporal mixing, plus benign duplicates | Sensitivity, specificity and unresolved checks |
| Miscalibration | Temperature scaling of fixed simulated probabilities | ECE, Brier, log loss, bin sensitivity |
| Real data | Pre-registered splits with independently trained MLP/CNN baselines | Performance, diagnostic flags, reproducible reports |
| Usability | Non-expert researchers complete a blinded audit task | Completion time, error rates, comprehension |

Keep simulations separate from real-data results; include independent replications and uncertainty. `examples/simulate_fwer.py` provides a small initial null experiment with a shared main classifier; it does not establish universal validity. No experimental outputs from future studies are claimed.
