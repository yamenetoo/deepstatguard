# v0.5.0 — weighted-start evidence and advanced diagnostics

## Weighted-start surveillance

`ChangeMonitor` tests a prespecified one-sided conditional-mean bound on one bounded endpoint. For upward surveillance, the null is E[X_t | F_(t-1)] <= tau for every t; the downward case reverses it. For each fixed admissible bet lambda, let g_t = 1 + lambda (X_t-tau). Each product starting at s is a nonnegative supermartingale under the null. Allocate weights w_s = 1/(s(s+1)), with unstarted mass 1/(n+1). The recursion R_n = g_n (R_(n-1)+w_n) starts at zero; E_n = mean_lambda(R_n) + 1/(n+1) starts at one. Thus E_n is a nonnegative supermartingale and Ville's inequality gives P(any crossing of 1/alpha) <= alpha. Log-domain recurrence uses O(K) storage and work per observation. The SQLite journal preserves the first crossing and rejects duplicate batch IDs and altered configurations. Do not reset the journal or replay observations. Allocate alpha across separate streams/directions externally. A crossing rejects the stream-wide null; it does not locate a change point or certify current risk. Late changes incur a start-weight penalty. This is a known weighted e-process construction, not a new theorem; see [Shin, Ramdas & Rinaldo (2024)](https://nejsds.nestat.org/journal/NEJSDS/article/59/info).

## Additional inference

- `e_bh`: sort valid e-values descending; choose the largest k with e_(k) >= m/(alpha*k). Reject the first k. This controls FDR for a fixed family under arbitrary dependence ([Wang & Ramdas](https://arxiv.org/abs/2009.02824)). Running maxima are not generally valid e-values. This is not online FDR across repeated looks.
- `cluster_mean_interval`: average the within-cluster bounded losses with equal weights across independent prespecified clusters. Hoeffding radius sqrt(log(2/alpha)/(2G)) for G clusters. No within-cluster independence is needed. This is not an individual-weighted estimand or a time-series correction.
- `mmd_permutation_test`: biased RBF MMD with pooled label-invariant median bandwidth and Monte Carlo permutation p=(1+#exceed)/(B+1). Exchangeability of pooled rows under the null must be justified. One fixed look; repeated tests require separate error control. No automatic universal drift threshold. [Gretton et al. (2012)](https://jmlr.org/papers/v13/gretton12a.html).

## Mathematical diagnostics

`empirical_ntk(J)` returns JJ^T for scalar-output parameter Jacobians. `empirical_fisher(G)` summarizes the observed score outer-product mean G^T G/n using squared singular values divided by n; the leading spectrum omits structural zeros when there are more parameters than observations. It is not the expected Fisher or necessarily the Hessian. `hessian_spectrum(H)` checks symmetry and reports eigenvalues, trace and numerical negative-curvature fraction. These are local diagnostics, not generalization bounds. PyTorch requires eval mode and scalar output per sample; JAX requires a pure differentiable scalar-output function. Dense size caps apply.

## Reproducible simulation

Run `python examples/simulate_change.py` from the repository root. See [JSON results](evidence/change_simulation.json). Two scenarios, 2,000 paths each, one endpoint/direction, alpha=0.05 per method, identical observations within each scenario, 800 pre-change Bernoulli(0.1) observations followed by 600 Bernoulli(0.1 or 0.2) observations. Both methods use the same six betting fractions. Post-change detection and median delay are conditional on no pre-change alarm (delay among detected paths only). These finite-simulation results do not prove general superiority; vary the pre-change duration, dependence structure, effect size and horizon before drawing broad conclusions.

## Validation and positioning

Local CPU tests: 83 passed, one skipped (TensorFlow unavailable), including JAX and PyTorch analytic Jacobian checks and exact recurrence comparisons. No live cloud or GPU validation. The new methods provide an integrated research-to-monitoring workflow; they are established statistical tools. No claim of mathematical priority, competitor superiority, or Google affiliation. A direct competitor benchmark and independent scientific validation remain open.
