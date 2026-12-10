# Changelog

## Unreleased

No change to the package. The declared minimum versions are now tested.

### Added
- CI job `minimum`: Python 3.8 with numpy 1.20.0, pandas 1.3.0, scikit-learn 1.0.0, scipy 1.7.0, matplotlib 3.4.0 and pytest 7.0.0 (`constraints-min.txt`), on the eight library test files. Before this the declared `python_requires>=3.8` and the lower bounds were never run; CI covered 3.10 to 3.13 with the newest packages. All eight files pass there (248 passed, 40 skipped) on Python 3.8 and 3.9, and on the lowest versions that have macOS arm64 wheels on 3.8, 3.9 and 3.10.
- `edge/mutation/`: 29 recorded mutants of the C port (27 detected with sanitizers, 25 without; the two survivors are equivalent) and the script that runs the host tests against them (`results.csv`, `README.md`); CI job `sanitize`. `tests/test_edge_ports.py` reads `GPE_EDGE_C_DIR` and `GPE_EDGE_EXTRA_CFLAGS`; unset, nothing changes.
- `mutation/`: 34 recorded mutants of the Python package and the script that runs the library tests against them (`results.csv`, `README.md`): 33 detected, the survivor is equivalent in practice. The first run left 8 alive; tests for the 7 real gaps were added (`TestPruningBoundaries` in `test_facts.py`, `TestFamilyAccounting` in `test_certified.py`).
- Tests of the C port at the largest supported size: a chain of depth 32 with 32 features on one path (compiled, online and AXp against Python at the default limit), and 16-bit feature indices above 255 in the rule hash. The first run showed that no earlier test reached either.

### Changed
- Tests that need a tree or a forest fitted on data with NaN are skipped on scikit-learn older than 1.3 (trees) or 1.4 (forests), which cannot build such a model (`tests/compat.py`). They failed there with "Input contains NaN". The package does not need these versions: it reads `missing_go_to_left` only when it exists.
- With numpy 1.20, matplotlib 3.4 needs Pillow older than 10.3 for plotting.
- `publish.yml` runs the whole test workflow first (`tests.yml` is callable with `workflow_call`); the release is built only if it passes. Before this a release reached PyPI whatever the tests said.

## 1.3.2 — 2026-11-30

Rules, counts and bounds are computed as in 1.3.1. What changed is what a certificate says about its bound and how a rule is read back from a bit mask.

### Added
- `Certificate.confidence_bound_valid`: whether `lower_bound` is a lower confidence bound of level `1 - delta`. It is `False` for `alpha_scheme='chain'` and for `interval='wilson'`, and `True` for the full path. `Certificate.threshold_certified` reads the same as `guarantee`. A certificate stored by an earlier version has no such key and gets the value from its other fields.
- `conditions_from_mask()` and `CompiledExplanations.rule_from_mask()` rebuild the rule of a leaf from its bit mask and the tree.

### Fixed
- **Certificate of the chain scheme.** Fixed-sequence testing certifies the event `precision >= min_precision` for the threshold chosen in advance. The certificate reported the statistic of the last passed test in `lower_bound`, which the documentation called a lower confidence bound, with `guarantee=True`. That statistic is not a confidence bound: it must not be compared with another threshold. `guarantee` keeps its meaning, the threshold is certified, and `confidence_bound_valid=False` now says that the number is not a bound. No rule or number changes.
- **Rules read back from masks.** A set bit keeps the literal at that depth of the path, but with merged literals the kept one stands for all bounds of its feature on the path and accepts a missing value only if every one of them does. Taking the literal of the path as it is lets through rows with missing values that an earlier node sends elsewhere. The masks and the stored rules were right; the documentation of `to_arrays()` suggested the bare decoding. Use `conditions_from_mask()`.
- **Leaves that no input reaches.** `compile_explanations` raised `RuntimeError` on a tree with such a leaf. scikit-learn 1.4 to 1.7 can grow them on data with missing values: a node sends NaN one way, and a deeper node of the same branch keeps only NaN. These leaves now get no entry and are listed in `CompiledExplanations.unreachable_leaves`; with `simultaneous=True` they take no share of the budget. `path_is_reachable()` in `gpe.tree_utils` tells them apart.
- `AnchorsWrapper` lost conditions when an anchor bounded one feature more than once. `anchor_exp.features()` has one entry per bound while `names()` has one string per feature, and 1.3.1 paired them position by position, so every feature after the first repeated one was matched to the wrong string and dropped. Names are now matched to features with repeats removed in order, as `anchor_tabular` builds them, and a mismatch raises instead of returning a shorter rule. Introduced in 1.3.1; earlier versions parsed the strings only.

## 1.3.1 — 2026-11-02

Rules differ from 1.3.0 only where the full path has no background rows: 0 of 6168 explanations per method otherwise (`experiments/results_release/`).

### Fixed
- **Missing values.** On a tree trained with NaN, a rule could be false on its own row. The path is now walked directly, because `decision_path` in scikit-learn 1.7 routes missing values differently from `predict`. `Condition.matches_missing` now follows the tree's routing, so a path rule selects exactly the rows of its leaf, NaN included. This holds for `GPEExplainer` and its variants, `CertifiedGPE`, which now accepts instances with missing values, `compile_explanations`, including leaves reached only by NaN, and `GPEEnsemble`.
- **Precision without evidence.** A rule with no background rows reported precision 1.0. It now reports NaN and `metadata['n_background'] == 0`, and NaN fails every threshold, so pruning never accepts such a rule. Previously pruning could pass through empty regions, which is the source of all rule changes above. Without any background data, precision and coverage are NaN. `precision_score` follows, and `aggregate_metrics` and `compare_explanations` skip undefined values and report how many remained.
- `Explanation.to_dict()` passes strict JSON (`json.dumps(..., allow_nan=False)`) for all methods and round-trips through `from_dict`. NaN becomes null, an infinity becomes the string `Infinity`.
- `str(rule)` called the purity of the leaf "confidence", which read as the precision of the rule. It now says "leaf purity". `GPEOptimal` no longer stores precision in that field. `to_natural_language()` no longer calls agreement with the model "accuracy".
- `GPECounterfactual` could return a point with the same class. It now finds the closest point of another class exactly, by moving x into the box of each leaf, checks the result against the model, and sets `found=False` when no point is reachable. `actionable_features=[]` was treated as all features.
- `GPEMultiResolution` and `GPEPareto` overwrote `min_precision` of the explainer. `GPEMultiResolution` silently replaced thresholds of the wrong length; it now raises `ValueError`.
- `GPEStable` used the global NumPy random state. It takes `random_state`, and results repeat.
- `GPEMonotonic` ignored the predicted class: "higher value, higher class" also argues for the lower class with a low value. It now swaps the direction for the lower class of a binary model.
- GPE-IT no longer warns on empty subsets.
- `simplify_conditions` on hand-made conditions: it dropped `in` conditions, ignored the missing-value flag when merging `>` with `>=` or `<` with `<=`, and merged conditions with different `float32_input`, all of which changed the selected rows. Paths read from a tree have none of these, and their rules are unchanged.

### Changed
- `GPEExplainer` and all variants reject regression trees, multi-output trees and unfitted models with a clear error. Regression trees never pruned, because precision compares classes.
- `GPEEnsemble` accepts only `RandomForestClassifier` and `GradientBoostingClassifier`. XGBoost models returned empty rules, and regressors could not prune.
- `min_precision` must be in (0, 1], and `feature_names` must match the model. Default names come from `feature_names_in_` if present.
- Background data, calibration data and batches may be DataFrames; an empty or misshapen matrix raises a clear `ValueError`.
- `metadata['meets_threshold']` on `GPEExplainer` and its variants, because some of them can miss `min_precision`.
- Removed claims of priority and of "formal stability guarantees" from docstrings: stability is an empirical estimate.

### Baselines
Published comparisons with these wrappers should be read with the notes below.
- `SHAPWrapper` flattened the 3D output of current `shap`, which mixed the values of features and classes. It now takes one value per feature for the predicted class and stores `metadata['top_features']`. Its rule is a conversion with an arbitrary margin and does not measure SHAP.
- `LIMEWrapper` kept one edge of the bin of x, which widened the rule and lowered its precision, and it lost features whose names contain spaces or hyphens. It now uses the indices and exact edges of the explainer. The number of features in a LIME rule is the `n_features` setting, not a result of the method.
- `AnchorsWrapper` lost conditions on such names and used bounds rounded to two decimals. It now uses `features()` and snaps bounds to the quartile edges. Its `precision` and `coverage` are those Anchors reports on its perturbation distribution; comparisons must recompute them on data.

### Tests
- New `tests/test_robustness.py`, `tests/test_baselines.py`, `tests/test_tree_utils.py`. All variants, the visualization module and the baseline wrappers now run in the test suite.

## 1.3.0 — 2026-11-02

### Added
- `CertifiedGPE`: rules from the decision path with a finite-sample lower bound on population precision, computed on a separate calibration set `X_cal`. Parameters: `delta`, `interval` (`clopper_pearson`, `hoeffding`, `wilson`), `alpha_scheme` (`uniform`, `layered`, `chain`), `search` (`exact` up to 20 literals by default, `greedy`), `min_lift`.
- `Certificate` on `Explanation`: K, n, lower bound, alpha, budget and lift fields.
- `compile_explanations()` and `CompiledExplanations`: a leaf-to-rule table with bit masks over the path, for lookups without background data. `simultaneous=True` makes certificates hold for the whole tree at once.
- `lower_bound()`, `min_coverage()`.
- `Explanation.metadata['n_background']` in `GPEExplainer`: 0 means the reported precision of 1.0 rests on no rows.
- `experiments/stage0_facts.py`.

### Fixed
- `GPEInformationTheoretic` could return rules below `min_precision` (in 1.2.0, up to 98.7% of explanations on a synthetic set): literals under `min_mutual_info` were skipped, so the search could stop short of the full path. It now selects by conditional mutual information and always reaches `min_precision` on the background data. `min_mutual_info` has no effect any more. Published GPE-IT numbers came from the old behaviour.
- Conditions taken from a tree now round the feature value to float32 before comparing, as sklearn does, so a path rule selects exactly the rows of its leaf.

## 1.2.0 — 2026-10-30

### Changed
- `GPEEnsemble` implements the three-phase consensus algorithm: path extraction with per-tree votes, threshold aggregation over the trees that voted for the ensemble's class (features used by at least M/2 + 1 trees), and consensus pruning down to `min_precision`. Replaces the forward-selection heuristic from 1.1.0.
- `GPEEnsemble` background predictions are computed once per background set (≈3× faster on the ensemble benchmark).
- `numpy<2` pin removed.

### Added
- `aggregation='weighted'`: tree votes weighted by individual accuracy on the training data (`y_train` optional; ensemble predictions are used when omitted).
- `Explanation.metadata` for `GPEEnsemble`: `voting_trees`, `candidates`, `consensus`, `meets_threshold`.
- Student Performance dataset loader and benchmark; ensemble benchmark script.
- CI on Python 3.10–3.13.

### Fixed
- `GPEMonotonic` ignored constraints on single-condition rules.
- `gpe.__version__` reported 1.0.1 in the 1.1.0 release.
- Lending Club file name in experiment scripts contained a Cyrillic «с».
- Unknown `aggregation` values now raise `ValueError` instead of being ignored.

## 1.1.0 — 2026-02-08
- Real-time `GPEEnsemble` and defense benchmarks.

## 1.0.1 — 2025-12-29
- Project URLs.

## 1.0.0 — 2025-12-29
- Initial release.
