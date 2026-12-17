# Competitive positioning and novelty roadmap

This is a documentation-based scope comparison, not a comprehensive search of all APIs, extensions, versions or literature. Competitors may provide equivalent workflows through composition or custom code. No claim that a competitor lacks a feature solely because it is not highlighted in its documentation.

| Project | Verified documented focus | DeepStatGuard positioning |
|---|---|---|
| Deepchecks | Train/test validation, drift and leakage-related checks, model evaluation | Overlap in diagnostics; DeepStatGuard foregrounds inferential eligibility, predeclared risk tolerances and simultaneous decisions |
| Evidently | ML/LLM evaluation and monitoring, metric reports and test suites; 100+ built-in metrics | Broader established monitoring toolkit; DeepStatGuard targets research-study design and conditional statistical evidence, now includes local batch monitoring, not full production observability |
| scikit-learn | Estimator pipelines, cross-validation, learning curves and predictive metrics | Used as dependency; DeepStatGuard orchestrates those primitives with assumption checks and risk decisions |
| MAPIE | Conformal prediction intervals/sets and risk control with theoretical guarantees | Major overlap in uncertainty and risk control; DeepStatGuard has only simple split conformal, plus a beginner-oriented broader audit workflow |

Primary sources, consulted during development:
- https://docs.deepchecks.com/stable/user-guide/tabular/auto_quickstarts/plot_quick_train_test_validation.html
- https://github.com/evidentlyai/evidently
- https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.learning_curve.html
- https://mapie.readthedocs.io/en/stable/content/getting-started/choosing-algorithm/

## Proposed research question
Can an assumption-aware, simultaneous evidence protocol reduce unjustified model-adequacy claims by non-expert researchers compared with point estimates or pointwise intervals, while preserving usability and useful power?

The implemented SRE combines Clopper–Pearson, Bonferroni, predeclared endpoints, an inconclusive outcome and exact marginal sample-size/power planning. These ingredients are established. Software integration is a potential practical contribution; mathematical novelty is not established. MAPIE and the wider risk-control literature must be reviewed before claiming a novel method.

## Prepublication validation plan
1. Preregister data-generating scenarios: independent and dependent endpoints; boundary and interior risks; small/large evaluation sets; rare classes; subgroup sizes; fixed selective thresholds. Compare false within-limit decisions, simultaneous coverage, inconclusive rates, power and runtime. Include Monte Carlo uncertainty.
2. Compare conservative SRE with pointwise CP, Bonferroni/Holm tests, and appropriate risk-control procedures, matching estimands and assumptions. Compare existing library outputs only where definitions align. Do not equate method comparison with software superiority.
3. Evaluate protocol violations separately: data leakage, group dependence, reused test sets and adaptive endpoint additions. Assess warning sensitivity and specificity; acknowledge undetectable violations.
4. Evaluate novice usability on realistic research tasks using preregistered outcomes (correct conclusions, task completion, time, subjective usability), with ethics approval if needed.
5. Explore improved multiplicity-aware bounds or hierarchical error allocations with proofs and power comparisons. This is future work, not an implemented novel theorem.

## External collaboration readiness
For a Google/Google Research-facing portfolio, prioritize reproducible open code, a tested Colab notebook, public versioned releases, credible independent benchmarks, contributions from others, and a concise technical report. A Google-compatible notebook does not imply any employment, collaboration, acceptance or endorsement. Current limitations: no GPU/real Colab run in this environment, no actual TensorFlow test, no published artifact or independent review.

## 0.3.0 monitoring positioning
The local monitor adds a durable, fixed-family, lifetime alpha-spending risk journal. The statistical ingredients (Bonferroni, Clopper–Pearson, summable alpha allocation) are established; their integration is the proposed software distinction. No claim of priority or operational superiority is established. Compare against production monitoring tools with common workloads and matched assumptions before making such a claim.

## 0.4.0: anytime monitoring
The combination of persistent bounded-risk e-processes, running-average confidence sequences, fixed-window LSRE, explicit error allocations, subgroup evidence and novice-oriented reports is an integration contribution. Sequential inference itself is well-established (Howard et al. 2021). No literature-wide priority or competing-software superiority claim is made. Evidently and Deepchecks cover operational monitoring; MAPIE covers conformal risk control; Prometheus/Grafana cover metric infrastructure. They may be complementary integrations rather than replacements. The included simulation compares statistical procedures at matched batch checkpoints, not packages or cloud throughput. Future research: calibrated change-point methods, dependence-aware multi-endpoint allocation, real-world benchmarks and novice usability.
