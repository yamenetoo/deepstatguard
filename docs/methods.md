# Statistical methods and assumptions

## Evaluation design

All predictive models must be fixed before examining the independent test set. Pre-specify comparisons and the analysis plan. Unit independence is a substantive study-design assumption, not something an array-based program can prove. For correlated patient visits, temporal observations or clustered data, descriptive outputs are provided and inferential procedures are disabled. The audit never automatically trains or tunes a model.

## Split screens

Pandas row hashes identify matching feature patterns, not necessarily duplicate subjects. Equal patterns can occur legitimately in discrete data, and hash collisions or different dtypes/representations can affect screening. Exact shared IDs and groups are checked when provided. Temporal order requires max(train time) < min(test time). Repeated groups in test or timestamps disable independent-row inference. Review preprocessing and target availability manually.

## Performance uncertainty

Accuracy Wilson score interval at level 1-alpha: with p=k/n and z=Phi^{-1}(1-alpha/2), center=(p+z²/(2n))/(1+z²/n) and half-width=z sqrt(p(1-p)/n+z²/(4n²))/(1+z²/n). Assumes independent Bernoulli correctness indicators with common success probability. Regression uses percentile nonparametric bootstrap of held-out observation-level absolute or squared errors, applying square root for RMSE. Finite relevant moments and independent, identically distributed observations are needed; small samples or heavy tails may yield poor intervals. Fixed-model uncertainty only. Bootstrap draws are deterministic for the specified seed.

Conservative normal approximation to test accuracy precision: n=ceil(z²/(4h²)); this is a planning approximation and neither a Wilson-width guarantee nor a training size requirement.

## Model comparison

For classifier A versus baseline B, the discordant correctness outcomes are wins and losses. Under equal marginal error rates and IID paired outcomes, conditioning on the total discordances gives Binomial(m, 1/2). The exact two-sided McNemar p-value uses this distribution. Regression uses the same conditional binomial calculation for the sign of the paired absolute error difference, testing equal probability of wins and losses among non-ties. Exact equality of floating-point absolute errors defines ties. No claim about equal expected MAE follows from this null. A positive mean loss improvement means A has smaller average loss than B. Paired bootstrap mean-loss intervals are pointwise, not adjusted or guaranteed simultaneously.

For m pre-specified comparisons, order p-values p_(1) ≤ ... ≤ p_(m). Holm-adjusted p_(i)=min(1,max_{j≤i} (m-j+1)p_(j)). Valid marginal p-values give strong FWER control even with dependent comparisons. Holm-adjusted rejection does not establish practical relevance. A non-rejection is not an equivalence or non-inferiority conclusion. The current report does not implement a global pass/fail validity hypothesis.

## Calibration and diagnostics

Top-label ECE partitions maximum class probability into equal-width bins and sums n_b/n times |accuracy_b-confidence_b|. The multiclass Brier score here is the sum of squared probability errors per row (binary version is twice the conventional positive-class-only Brier score). Log loss uses a numerical clipping floor of 1e-15. Binary AUC uses the probability of the second supplied class. Confusion matrix and macro F1 use observed true and predicted labels. Balanced accuracy averages recall over true classes observed in the test set. Missing classes can limit interpretation. ECE does not verify calibration; calibration and discrimination both affect proper scores. Train/test gaps, imbalance (minority/majority <0.2), training loss histories and seed stability are descriptive; they are not hypothesis tests. Training history refers to a validation set, never the final test set.

## References

- Holm, S. (1979). A simple sequentially rejective multiple test procedure. Scandinavian Journal of Statistics 6(2), 65–70. https://www.jstor.org/stable/4615733
- Wilson, E. B. (1927). Probable inference, the law of succession, and statistical inference. JASA 22, 209–212. https://doi.org/10.1080/01621459.1927.10502953
- McNemar, Q. (1947). Note on the sampling error of the difference between correlated proportions or percentages. Psychometrika 12, 153–157. https://doi.org/10.1007/BF02295996
- Kapoor, S. and Narayanan, A. (2023). Leakage and the reproducibility crisis in machine-learning-based science. Patterns. https://doi.org/10.1016/j.patter.2023.100804.
- scikit-learn common pitfalls: https://scikit-learn.org/stable/common_pitfalls.html
- scikit-learn calibration: https://scikit-learn.org/stable/modules/calibration.html
