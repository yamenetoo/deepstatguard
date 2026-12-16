# Anytime evidence in production (0.4.0)

## Different estimands, different decisions
The existing ProductionMonitor LSRE reports separate fixed-window Bernoulli risks with a summable family error allocation. AnytimeMonitor consumes new, ordered bounded observations X_t in [0,1] and reports a confidence sequence for the running average of conditional means mu_t=E[X_t|F_(t-1)]. Neither implies that the instantaneous risk or future risk is safe. For a stationary conditional mean, the average is that common mean. Predeclare the family, limits, observation unit, stream order, sampling and missingness rules. Do not select outcomes retrospectively, replay observations, reset the journal to regain alpha or treat informative labels as random. A unique batch ID is not a guarantee of unique observations. No automatic check can establish these assumptions. Use separate descriptive monitoring for changes and delayed labels; a missed endpoint prevents an anytime update. SQLite is local single-journal storage, not a distributed service or tamper-proof ledger.

## Normal-mixture confidence sequence
Conditional Hoeffding's lemma gives E[exp(lambda*(X_t-mu_t))|F_(t-1)] <= exp(lambda²/8). Let S_n=sum(X_t-mu_t) and V_n=n/4. The exponential supermartingale exp(lambda*S_n-lambda²*V_n/2) mixed over N(0,1/rho), rho>0 fixed before data, yields

M_n = sqrt(rho/(V_n+rho)) exp(S_n²/(2*(V_n+rho))).

Ville's inequality bounds P(sup_n M_n >= 1/a) by a. Inverting, the average conditional mean lies in the sample mean plus/minus sqrt((V_n+rho)*[log(1+V_n/rho)+2 log(1/a)])/n, clipped to [0,1], simultaneously for all n with probability at least 1-a. No independent sampling across endpoints is required. Adaptation is permitted only when the conditional-mean model and boundedness remain valid. See Howard et al., Annals of Statistics (2021), https://doi.org/10.1214/20-AOS1991.

## Directional e-processes
For fixed threshold tau in (0,1), and fixed f in (0,1), upward factors are 1+(f/tau)*(X_t-tau). Under H_up: E[X_t|F_(t-1)] <= tau at every t, they are positive with conditional expectation <=1. Downward factors are 1-(f/(1-tau))*(X_t-tau), under H_down: E[X_t|F_(t-1)] >= tau at every t. Products are nonnegative supermartingales starting at 1. An equally weighted mixture over fixed fractions is also a supermartingale; threshold 1/a gives a level-a anytime test. The code works in log space and retains within-batch maxima. Rejection means evidence against a historical universal null, not a current change-point estimate. Both directions can reject for a nonstationary process; this is not a contradiction. This is not a resettable CUSUM or a detector with a guaranteed delay.

## Joint error budget
For m endpoints, allocate alpha/(2m) to each two-sided CS and alpha/(4m) to each of the 2m directional tests. Union bound gives total probability <=alpha of any CS coverage failure or false rejection of any true directional null, at any time, under their respective assumptions. No time-based alpha spending is needed for these processes. This is a conservative family guarantee; it does not jointly cover a separate LSRE instance, a different model stream, a post hoc subgroup analysis or descriptive alerts. If running multiple protocols, allocate an overarching budget in advance. These are established methods; the persistent integrated protocol is the software contribution, not a new theorem.

## API
```python
from deepstatguard import AnytimeMonitor
with AnytimeMonitor({'error': .10, 'service_failure': .02}, database='anytime.db', stream_id='model-v1') as m:
    r = m.update('batch-001', {'error': [0,1,0], 'service_failure': [0,0,0]}, assumptions_confirmed=True)
    print(r['endpoints'])
```
Supply the same config on reopen. Only aggregate state is stored; protect journal access and do not use sensitive data in identifiers. Bounds can be wide. For rapidly changing risk use fixed-window LSRE and descriptive drift, not the cumulative average alone.

## Additional diagnostics
`multivariate_shift`: reference-standardized sliced Wasserstein, biased RBF MMD² (median reference squared-distance bandwidth), covariance/correlation Frobenius distances and mean L2 shift. Finite numeric inputs, seed and capped subsampling. Distances are descriptive; no calibrated p-values, no universal thresholds. `subgroup_risk`: prespecified subgroup conditional error intervals with Bonferroni, empty groups unassessed. Observed gap is descriptive, not fairness certification. `slo_summary`: latency tail and exceedance rates. Any bounded adverse event can enter AnytimeMonitor only under its assumptions.
