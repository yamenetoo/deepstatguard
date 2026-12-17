# API and input contract

`Auditor` accepts keyword-only inputs:

- `y_test` and `y_pred`: aligned 1-D arrays with at least two observations. Classification labels should be consistently typed strings or integer labels; regression must be finite numeric. Or provide fitted `model` and `X_test` (model must support `.predict`).
- `X_train`, `X_test`: arrays shaped `(n, ...)`, numeric or consistently typed tabular data. For PyTorch use dense numeric tensors/arrays. Feature columns and preprocessing representation must be identical across splits. No image near-duplicate detection.
- `y_train`, `y_train_pred`: optional aligned training labels and predictions. When model and training features are supplied, predictions can be generated automatically.
- `probabilities`: finite `(n, k)` array with rows summing to one; `classes` explicitly specifies column order. For binary single-column probabilities, construct `[1-p, p]` first. The calibration diagram is based on probability argmax, even if supplied hard predictions use another threshold.
- `baselines`: mapping from names to fixed aligned prediction vectors. Never tune these using test data.
- `train_ids`, `test_ids`: unique nonmissing IDs; `train_groups`, `test_groups`: nonmissing cluster IDs; `train_times`, `test_times`: timestamps convertible by pandas. Both splits are required per check. Training size comes from features or labels.
- `seed_predictions`: array `(number_of_runs, n)` with at least two training runs on the same held-out observations; results are descriptive. `history=(train_loss, validation_loss)` uses aligned finite vectors.
- `design`: unknown (default), iid, grouped, temporal. `test_untouched`: false by default. These are declarations, not verified claims.
- `alpha`, `n_resamples` (>=100), `random_state`, `precision`: statistical settings; precision is desired accuracy half-width for approximate sample-size planning.

`Auditor.run()` returns `AuditResult`. `result.data` and `result.to_dict()` expose the structured results, including the conditions that disabled inference. `result.report(path=None, format="html")` returns a string and optionally writes to a path (parent directory must exist). Supported formats: html, json, markdown. `Auditor.report` is a convenience after `run`.

`TorchAdapter(model, task="classification", classes=[...], output="logits", batch_size=256, device=None)` supports single float32 tensor inputs and single tensor output. The model must already be on the selected device; the adapter does not move it. Binary one-logit output uses sigmoid; multiclass uses softmax. For already normalized outputs choose `output="probabilities"`. Regression allows one scalar per example. The adapter restores training flags and does not update model parameters. Custom dtypes, tuples, dictionaries, multi-input or multi-output models require externally supplied predictions.

## Advanced diagnostics (0.5)

- `ChangeMonitor(limit, database=..., stream_id=..., direction="up", alpha=.05)`: persistent single-endpoint, single-direction weighted-start sequential test. Use `update(batch_id, events, assumptions_confirmed=True)` only for justified fresh bounded observations. Context manager closes the journal.
- `e_bh(evalues, alpha=.05)`: Boolean rejection mask in input order for a fixed family of valid e-values.
- `cluster_mean_interval(cluster_losses, independent_clusters=True)`: equal-cluster-weight bounded-loss interval.
- `mmd_permutation_test(reference, current, exchangeable=True, permutations=499, seed=0)`: one-look multivariate two-sample test.
- `empirical_ntk`, `empirical_fisher`, `hessian_spectrum`, `torch_scalar_jacobian`, `jax_scalar_jacobian`: dense local geometry diagnostics.

See [assumptions, proofs and validation](validation-v5.md) before applying inferential functions.
