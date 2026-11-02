"""
All benchmark tables from the raw files, by one command.

    python -m experiments.bench2026.report

The unit of inference is the dataset (Benavoli et al., 2016). Inside a dataset:
instances -> mean per predicted class -> mean of classes -> mean over seeds.
Output: experiments/results_bench2026/tables/
"""

import glob
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon

from .data import CASE_STUDIES

OUT_DIR = Path(__file__).resolve().parent.parent / "results_bench2026"
TABLES = OUT_DIR / "tables"

METRICS = [
    "n_features", "length", "precision_E", "share_below_tau", "share_undetermined", "coverage_E",
    "additive_lift", "sufficient", "minimal", "uniform_precision", "feature_sufficiency", "empty",
    "share_failed",
]
# Compared across methods with the tests; the rest are descriptive
TESTED = ["n_features", "precision_E", "share_below_tau", "coverage_E", "additive_lift", "feature_sufficiency"]
ROPE = {"precision_E": 0.01, "n_features": 0.25, "length": 0.25}
REFERENCE = {"tree": "gpe_core", "forest": "gpe_ensemble"}
KEY_PAIRS = [
    ("gpe_core", "lmpaxp_empirical"), ("gpe_core", "gpe_feature_unit"),
    ("certified_exact", "gpe_core"), ("lmpaxp_empirical", "lmpaxp_uniform"),
]


def load_raw(raw_dir=None):
    raw_dir = Path(raw_dir or OUT_DIR / "raw")
    frames = [pd.read_csv(path) for path in sorted(glob.glob(str(raw_dir / "*.csv.gz")))]
    frame = pd.concat(frames, ignore_index=True)
    for column in ("stability", "jaccard_features", "jaccard_literals"):
        if column not in frame:
            frame[column] = np.nan
    return frame


def load_models(raw_dir=None):
    raw_dir = Path(raw_dir or OUT_DIR / "raw")
    return pd.DataFrame([json.loads(Path(path).read_text()) for path in sorted(glob.glob(str(raw_dir / "*.model.json")))])


def apply_gate(rows, models):
    """Runs whose model failed the quality gate leave every analysis; the list is reported."""
    passed = models.loc[models["gate_passed"], ["dataset", "model", "seed"]]
    return rows.merge(passed, on=["dataset", "model", "seed"])


def as_float(column):
    """True/False/NaN from a CSV as 1.0/0.0/NaN."""
    mapped = column.astype(object).map({True: 1.0, False: 0.0, "True": 1.0, "False": 0.0})
    return pd.to_numeric(mapped, errors="coerce").astype(float)


def instance_values(rows):
    """Per-instance values, with failures counted and undetermined precision left out of means."""
    main = rows[rows["stability"].isna()].copy()
    for column in ("n_features", "length", "coverage_E", "additive_lift", "precision_E", "uniform_precision",
                   "feature_sufficiency", "support_E"):
        if column in main:
            main[column] = pd.to_numeric(main[column], errors="coerce").astype(float)
    for column in ("sufficient", "minimal", "empty", "determined", "below_tau_certain"):
        if column in main:
            main[column] = as_float(main[column])

    main["share_failed"] = (main["status"] != "ok").astype(float)
    failed = main["status"] != "ok"
    for column in ("n_features", "length", "coverage_E", "additive_lift", "precision_E", "uniform_precision",
                   "sufficient", "minimal", "empty", "feature_sufficiency", "support_E", "determined"):
        if column in main:
            main.loc[failed, column] = np.nan

    # A rule with too little support on E has no held-out precision; attribution methods have no rule
    undetermined = main["determined"] == 0.0
    main["share_undetermined"] = 1.0 - main["determined"]
    main.loc[undetermined, ["precision_E", "additive_lift"]] = np.nan
    main["share_below_tau"] = main["below_tau_certain"]
    main.loc[main["determined"] != 1.0, "share_below_tau"] = np.nan
    return main


def dataset_values(main, metrics=METRICS):
    """(dataset, model, method) x metric: class-balanced inside a seed, then the mean of seeds."""
    present = [m for m in metrics if m in main]
    by_class = main.groupby(["dataset", "model", "seed", "method", "predicted"])[present].mean()
    by_seed = by_class.groupby(["dataset", "model", "seed", "method"]).mean()
    return by_seed.groupby(["dataset", "model", "method"]).mean().reset_index()


def holm(pvalues):
    """Holm's step-down adjustment; NaN stays NaN."""
    p = np.asarray(pvalues, dtype=float)
    out = np.full(p.shape, np.nan)
    valid = np.flatnonzero(~np.isnan(p))
    order = valid[np.argsort(p[valid], kind="stable")]
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, (len(order) - rank) * p[index])
        out[index] = min(1.0, running)
    return out


def benjamini_hochberg(pvalues):
    p = np.asarray(pvalues, dtype=float)
    out = np.full(p.shape, np.nan)
    valid = np.flatnonzero(~np.isnan(p))
    order = valid[np.argsort(p[valid], kind="stable")]
    running = 1.0
    for rank in range(len(order) - 1, -1, -1):
        running = min(running, p[order[rank]] * len(order) / (rank + 1))
        out[order[rank]] = running
    return out


def median_ci(differences, n_boot=5000, seed=0):
    rng = np.random.default_rng(seed)
    differences = np.asarray(differences, dtype=float)
    picks = rng.integers(0, len(differences), (n_boot, len(differences)))
    medians = np.median(differences[picks], axis=1)
    return float(np.quantile(medians, 0.025)), float(np.quantile(medians, 0.975))


def compare_to_reference(values, metric, reference):
    """Friedman over complete datasets, then Wilcoxon against the reference with Holm."""
    wide = values.pivot(index="dataset", columns="method", values=metric)
    wide = wide.dropna(axis=1, how="all")
    if reference not in wide:
        return None, pd.DataFrame()
    complete = wide.dropna(axis=0)
    friedman = float("nan")
    if complete.shape[1] >= 3 and complete.shape[0] >= 3:
        constant = complete.nunique(axis=1).le(1).all()
        if not constant:
            friedman = float(friedmanchisquare(*[complete[c] for c in complete.columns]).pvalue)
    rows = []
    for method in wide.columns:
        if method == reference:
            continue
        pair = wide[[reference, method]].dropna()
        difference = pair[reference] - pair[method]
        if len(pair) < 5:
            p = float("nan")
        elif np.allclose(difference, 0):
            p = 1.0
        else:
            p = float(wilcoxon(pair[reference], pair[method], zero_method="pratt").pvalue)
        low, high = median_ci(difference) if len(pair) else (float("nan"), float("nan"))
        rows.append(dict(metric=metric, reference=reference, method=method, n_datasets=len(pair),
                         reference_mean=pair[reference].mean(), method_mean=pair[method].mean(),
                         median_difference=difference.median(), ci_low=low, ci_high=high, p=p))
    table = pd.DataFrame(rows)
    if len(table):
        table["p_holm"] = holm(table["p"])
    return friedman, table


def bayesian_pair(a, b, rope):
    """P(a better), P(equivalent within rope), P(b better), for 'larger is more'."""
    import baycomp

    probabilities = baycomp.two_on_multiple(np.asarray(a, float), np.asarray(b, float), rope=rope)
    return tuple(float(v) for v in probabilities)


def stability_table(rows):
    stable = rows[rows["stability"].notna()]
    if stable.empty:
        return pd.DataFrame()
    by_seed = stable.groupby(["dataset", "model", "seed", "method", "stability"])[["jaccard_features", "jaccard_literals"]].mean()
    by_dataset = by_seed.groupby(["dataset", "model", "method", "stability"]).mean()
    return by_dataset.groupby(["model", "method", "stability"]).mean().reset_index()


def distribution_table(main):
    """Compactness needs more than a mean: median and p90 per model and method."""
    out = main.groupby(["model", "method"])["n_features"].agg(
        mean="mean", median="median", p90=lambda v: v.quantile(0.9), n="count"
    )
    return out.reset_index()


def excluded_table(models):
    failed = models.loc[~models["gate_passed"]]
    return failed[["dataset", "model", "seed", "balanced_accuracy", "predicted_minority_share", "minority_share"]]


def uniform_vs_empirical(values):
    """N3: rules chosen under one measure, judged on held-out real rows and under the uniform measure."""
    pick = values[values["method"].isin(["lmpaxp_uniform", "lmpaxp_empirical", "gpe_core", "certified_exact"])]
    keep = ["dataset", "model", "method", "n_features", "precision_E", "share_below_tau", "uniform_precision", "coverage_E"]
    return pick[[c for c in keep if c in pick]]


def build(raw_dir=None, out=None):
    out = Path(out or TABLES)
    out.mkdir(parents=True, exist_ok=True)
    rows, models = load_raw(raw_dir), load_models(raw_dir)
    excluded_table(models).to_csv(out / "excluded_models.csv", index=False)
    models.groupby("model")[["accuracy", "balanced_accuracy", "roc_auc", "auprc"]].mean().to_csv(
        out / "model_quality.csv", float_format="%.4f"
    )
    models.to_csv(out / "models.csv", index=False, float_format="%.4f")

    gated = apply_gate(rows, models)
    # Case studies are described on their own and stay out of every test across datasets
    is_case = gated["dataset"].isin(CASE_STUDIES)
    if is_case.any():
        cases = dataset_values(instance_values(gated[is_case]))
        cases.to_csv(out / "case_studies.csv", index=False, float_format="%.5f")
    gated = gated[~is_case]
    main = instance_values(gated)
    values = dataset_values(main)
    values.to_csv(out / "by_dataset.csv", index=False, float_format="%.5f")
    values.drop(columns="dataset").groupby(["model", "method"]).mean().to_csv(out / "by_method.csv", float_format="%.4f")
    distribution_table(main).to_csv(out / "n_features_distribution.csv", index=False, float_format="%.3f")
    stability_table(gated).to_csv(out / "stability.csv", index=False, float_format="%.4f")
    uniform_vs_empirical(values).to_csv(out / "n3_uniform_vs_empirical.csv", index=False, float_format="%.5f")
    main.groupby(["model", "method"])["status"].value_counts().rename("n").reset_index().to_csv(
        out / "status.csv", index=False
    )

    tests, globals_ = [], []
    for model, part in values.groupby("model"):
        reference = REFERENCE["tree" if model.startswith("DT") else "forest"]
        for metric in TESTED:
            friedman, table = compare_to_reference(part, metric, reference)
            if table is None or table.empty:
                continue
            globals_.append(dict(model=model, metric=metric, friedman_p=friedman))
            tests.append(table.assign(model=model))
    tests = pd.concat(tests, ignore_index=True)
    tests["p_bh_all_metrics"] = benjamini_hochberg(tests["p"])
    tests.to_csv(out / "wilcoxon_vs_reference.csv", index=False, float_format="%.5g")
    pd.DataFrame(globals_).to_csv(out / "friedman.csv", index=False, float_format="%.5g")

    bayes = []
    for model, part in values[values["model"].str.startswith("DT")].groupby("model"):
        for a, b in KEY_PAIRS:
            for metric, rope in ROPE.items():
                wide = part.pivot(index="dataset", columns="method", values=metric)
                if a not in wide or b not in wide:
                    continue
                pair = wide[[a, b]].dropna()
                if len(pair) < 5:
                    continue
                try:
                    p_a, p_rope, p_b = bayesian_pair(pair[a], pair[b], rope)
                except Exception as error:
                    warnings.warn(f"baycomp failed on {model} {a} {b} {metric}: {error}")
                    continue
                bayes.append(dict(model=model, a=a, b=b, metric=metric, rope=rope, n_datasets=len(pair),
                                  p_a_larger=p_a, p_equivalent=p_rope, p_b_larger=p_b))
    pd.DataFrame(bayes).to_csv(out / "bayesian_key_pairs.csv", index=False, float_format="%.4f")
    return out


if __name__ == "__main__":
    print(build())
