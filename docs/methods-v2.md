# Mathematical methods and evidence contract

## Simultaneous risk envelope (SRE)

For fixed endpoints j=1,...,m, define Bernoulli adverse outcomes Z_ij and risk p_j. An endpoint may be a fixed model, predeclared subgroup, or fixed confidence acceptance rule. The test units must be IID conditional on frozen training artifacts. Acceptance must be a fixed function of the input and model, not the test outcome. Subsets can overlap; cross-endpoint independence is not required. Let n_j be the number of eligible test units and K_j their event count. Conditional on the fixed subgroup/acceptance count, K_j is binomial under IID sampling. Empty endpoints remain not assessed.

Set δ=α/(2m). The lower bound is BetaQuantile(δ; K_j,n_j−K_j+1) if K_j>0, else 0. The upper bound is BetaQuantile(1−δ;K_j+1,n_j−K_j) if K_j<n_j, else 1. Each tail has noncoverage at most δ. The union bound gives simultaneous coverage ≥1−α for this predeclared family, even if endpoints are dependent. Report within_limit if U_j≤τ_j, above_limit if L_j>τ_j, inconclusive otherwise. If eligibility is not established, do not report inferential bounds.

This controls false directional decisions within the declared family, not all analyses in the package, not arbitrary future adaptive endpoints and not a universal model-validity guarantee. Choosing a threshold from the fixed family is covered by the simultaneous statement; adding thresholds after seeing results is not. `Auditor` gates on user attestations and detected blockers; standalone functions assume the caller has assessed design. Unobserved leakage cannot be ruled out.

## Evaluation sample size and power

Zero observed events gives U=1−δ^(1/n). Minimum n for U≤τ is ceil(log δ / log(1−τ)). This is a best-case evaluation sample size, not guaranteed power or training size. Exact marginal power for risk p is P_p(K≤k*) with k* the greatest k such that BinomialCDF(k;n,τ)≤δ. For accuracy precision planning, n≈ceil(z²/(4h²)) is a worst-case normal approximation, not an exact Wilson guarantee.

## Paired performance

McNemar tests equal marginal error probabilities for paired classifications. A regression sign test assesses equal win/loss probability among non-ties, not equal mean absolute errors. Holm controls FWER for a fixed family of valid p-values. Percentile bootstrap intervals are approximate and pointwise. For bounded paired losses A,B∈[0,b], D=B−A lies in [−b,b]. Hoeffding yields a simultaneous two-sided interval centered at mean(D) with radius b sqrt(2 log(2m/α)/n), clipped to [−b,b]. Clipping an unbounded scientific loss changes the estimand; do not silently clip.

## Calibration and discrimination

For class probabilities p_ik, multiclass Brier is mean_i Σ_k(p_ik−1{y_i=k})² (unscaled). Log loss is mean negative log true-class probability with a numerical floor 1e−15. Top-label ECE is Σ_b n_b/n |accuracy_b−mean_confidence_b| using equal-width bins; MCE is the maximum such gap over occupied bins. These depend on binning and are descriptive. AUC and average precision are one-vs-rest over classes with both positive and negative observations; macro averages are over those eligible classes. Entropy is −Σ p log p in nats. Labels must correspond to probability column order; the audit requires maximum-probability decisions. Other decisions can be audited separately without probabilities.

## Regression and data shift

Residual e=prediction−truth. MAE=mean |e|, RMSE=sqrt(mean e²), SMAPE=200 mean(|e|/(|y|+|prediction|)), zero/zero contributes zero. MAPE excludes y=0 and reports its eligible count. Correlations are undefined for constant input. KS is the supremum ECDF distance; Wasserstein and energy distance use original feature units; JSD/PSI use reference quantile bins with pseudocount .5 and open outer bins. These are screens, not calibrated shift decisions. Exact-row duplicates use equality of compatible numeric values; do not infer leakage absence from a negative screen.

## Split conformal

Using separate calibration samples with frozen predictor, rank k=ceil((n+1)(1−α)). Use kth ordered absolute residual for regression, or kth ordered score 1−p_true for LAC sets. If k>n, use +∞ (unbounded interval/all classes). For exchangeable calibration and future scores, marginal coverage is at least 1−α; conditional/subgroup coverage or extrapolation is not guaranteed. `predict` for classification returns a boolean membership matrix in explicit class order.

## Matrix and representation geometry

Singular values σ_i determine spectral norm σ_max and Frobenius norm sqrt(Σσ²). Stable rank=Σσ²/σ_max²; effective rank=exp(−Σp_i log p_i) for p_i=σ_i/Σσ_i. Participation ratio of centered embedding covariance spectrum is (Σσ²)²/Σσ⁴. Linear CKA for centered X,Y is ||XᵀY||_F²/(||XᵀX||_F||YᵀY||_F). Zero-denominator results are explicitly undefined or zero where documented. These measure geometry, not functional neuron significance or causality. Complexity of SVD and dense products limits large embeddings.

## References (established techniques)
- Clopper & Pearson (1934), Biometrika, https://doi.org/10.1093/biomet/26.4.404
- Holm (1979), Scandinavian Journal of Statistics 6(2), 65–70.
- Hoeffding (1963), JASA, https://doi.org/10.1080/01621459.1963.10500830
- Guo et al. (2017), On Calibration of Modern Neural Networks, https://proceedings.mlr.press/v70/guo17a.html
- Angelopoulos & Bates, A Gentle Introduction to Conformal Prediction, https://arxiv.org/abs/2107.07511
- Kornblith et al. (2019), Similarity of Neural Network Representations Revisited, https://proceedings.mlr.press/v97/kornblith19a.html
