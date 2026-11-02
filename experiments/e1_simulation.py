"""
E1: does a rule's population precision reach tau as often as each method claims?

Population precision p(S) is known exactly here, which no benchmark on real data
can offer, because every design knows the distribution P:

    A  natural trees, x ~ P, averaged over trees and calibration sets
    B  fixed tree and leaf, many calibration sets: the literal reading of Prop. 2.1
    C  adversarial trees: every literal is cheap to drop, the sum of them is not
    D  real tabular data taken as the population, calibration rows drawn with replacement
    E  assumptions broken on purpose: calibration on the training rows, and a shift in P

All rules come from the code in gpe/. Only the bookkeeping is here.

Usage:
    GPE_DOCS_DIR=/path/to/csvs python experiments/e1_simulation.py all --workers 14
    python experiments/e1_simulation.py report
Output: experiments/results_e1/
"""

import argparse
import json
import math
import os
import platform
import subprocess
import sys
import time
import warnings
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from scipy.special import ndtr
from scipy.stats import binomtest
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import gpe  # noqa: E402
from gpe import CertifiedGPE, GPEExplainer  # noqa: E402
from gpe.explanation import Rule  # noqa: E402
from gpe.tree_utils import get_leaf_paths, representative_instance, simplify_conditions  # noqa: E402

OUT_DIR = ROOT / "experiments" / "results_e1"
TAU = 0.95
DELTA = 0.05
TOLERANCE = 1e-9  # float32 rounding of thresholds moves masses by about 1e-7 of a box edge


# ----------------------------------------------------------------------------
# Exact population precision
# ----------------------------------------------------------------------------

class BoxTruth:
    """p(S) under independent features with known marginal CDFs."""

    def __init__(self, tree, cdf, n_features):
        self.cdf = cdf
        self.n_features = n_features
        self.classes = tree.classes_
        tree_ = tree.tree_
        leaves, lows, highs = [], [], []
        stack = [(0, np.full(n_features, -np.inf), np.full(n_features, np.inf))]
        while stack:
            node, low, high = stack.pop()
            left, right = tree_.children_left[node], tree_.children_right[node]
            if left == right:
                leaves.append(node)
                lows.append(low)
                highs.append(high)
                continue
            j, t = tree_.feature[node], tree_.threshold[node]
            left_high = high.copy()
            left_high[j] = min(high[j], t)
            right_low = low.copy()
            right_low[j] = max(low[j], t)
            stack.append((left, low, left_high))
            stack.append((right, right_low, high))
        self.leaves = np.array(leaves)
        self.low = np.array(lows)
        self.high = np.array(highs)
        self.leaf_class = tree.classes_[np.argmax(tree_.value[self.leaves, 0, :], axis=1)]
        self.mass = np.prod(np.clip(cdf(self.high) - cdf(self.low), 0, None), axis=1)
        self.mass_of_leaf = dict(zip(self.leaves.tolist(), self.mass.tolist()))
        self.cache = {}

    def base_rate(self, c):
        return float(self.mass[self.leaf_class == c].sum() / self.mass.sum())

    def precision(self, conditions, c):
        key = (tuple(sorted((x.feature_index, x.operator, float(x.threshold)) for x in conditions)), c)
        if key not in self.cache:
            low = np.full(self.n_features, -np.inf)
            high = np.full(self.n_features, np.inf)
            for cond in conditions:
                j = cond.feature_index
                if cond.operator == ">":
                    low[j] = max(low[j], cond.threshold)
                else:
                    high[j] = min(high[j], cond.threshold)
            region = float(np.prod(np.clip(self.cdf(high) - self.cdf(low), 0, None)))
            if region <= 0:
                self.cache[key] = 1.0
            else:
                pick = self.leaf_class == c
                inter_low = np.maximum(self.low[pick], low)
                inter_high = np.minimum(self.high[pick], high)
                masses = np.prod(np.clip(self.cdf(inter_high) - self.cdf(inter_low), 0, None), axis=1)
                self.cache[key] = min(1.0, float(masses.sum() / region))
        return self.cache[key]


class PopulationTruth:
    """p(S) when the population is a finite table, sampled with replacement."""

    def __init__(self, tree, X_pop):
        self.X = X_pop
        self.pred = tree.predict(X_pop)
        leaf_ids = tree.apply(X_pop)
        self.mass_of_leaf = {
            int(leaf): float(share)
            for leaf, share in zip(*np.unique(leaf_ids, return_counts=True))
        }
        total = sum(self.mass_of_leaf.values())
        self.mass_of_leaf = {leaf: count / total for leaf, count in self.mass_of_leaf.items()}
        self.cache = {}

    def base_rate(self, c):
        return float((self.pred == c).mean())

    def precision(self, conditions, c):
        key = (tuple(sorted((x.feature_index, x.operator, float(x.threshold)) for x in conditions)), c)
        if key not in self.cache:
            mask = Rule(conditions=list(conditions)).evaluate_batch(self.X)
            self.cache[key] = float((self.pred[mask] == c).mean()) if mask.any() else 1.0
        return self.cache[key]


# ----------------------------------------------------------------------------
# Methods
# ----------------------------------------------------------------------------

class CachedGPE(GPEExplainer):
    """GPE-Core with the model's predictions on the background cached; same rules."""

    def __init__(self, model, X_background, **kwargs):
        super().__init__(model, **kwargs)
        self._bg, self._bg_pred = X_background, model.predict(X_background)

    def _calculate_precision(self, rule, prediction, X):
        if X is not self._bg:
            return super()._calculate_precision(rule, prediction, X)
        mask = rule.evaluate_batch(X)
        return float((self._bg_pred[mask] == prediction).mean()) if mask.any() else float("nan")


class UncorrectedGPE(CertifiedGPE):
    """Greedy search testing every candidate at a level with no family correction."""

    def __init__(self, *args, level_of_k=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.level_of_k = level_of_k

    def _level_function(self, k, budget, family_total, n_leaves):
        alpha = self.level_of_k(k, budget)
        return lambda size: alpha


def k2_level(k, budget):
    """Bonferroni on the k(k+1)/2 tests a greedy run performs at most."""
    return budget / (k * (k + 1) / 2)


def make_methods(tree, X_cal, X_train, names=None):
    def cert(**kwargs):
        return CertifiedGPE(tree, X_cal, min_precision=TAU, delta=DELTA, **kwargs)

    def uncorrected(level, search="greedy", interval="clopper_pearson"):
        return UncorrectedGPE(
            tree, X_cal, min_precision=TAU, delta=DELTA, level_of_k=level, search=search, interval=interval
        )

    table = {
        "gpe_train": lambda: CachedGPE(tree, X_train, min_precision=TAU),
        "gpe_cal": lambda: CachedGPE(tree, X_cal, min_precision=TAU),
        "wilson_none": lambda: uncorrected(lambda k, b: b, interval="wilson"),
        "cp_none": lambda: uncorrected(lambda k, b: b),
        "cp_k2_greedy": lambda: uncorrected(k2_level),
        "cp_k2_exact": lambda: uncorrected(k2_level, search="exact"),
        "certified_exact": lambda: cert(search="exact"),
        "certified_greedy": lambda: cert(search="greedy"),
        "certified_layered": lambda: cert(alpha_scheme="layered", search="exact"),
        "certified_chain": lambda: cert(alpha_scheme="chain"),
        "certified_hoeffding": lambda: cert(interval="hoeffding", search="exact"),
        "certified_lift": lambda: cert(search="exact", min_lift=0.02),
    }
    return {name: make() for name, make in table.items() if names is None or name in names}


def leaf_rule(method, x, background):
    """Explanation of the leaf of x; certified methods use their own calibration set."""
    if isinstance(method, CertifiedGPE):
        return method._explain_leaf(x)
    return method.explain(x, background)


def evaluate(tree, truth, leaves_paths, methods, X_cal, X_train):
    """One line per method: what the rules of all leaves did, weighted by leaf mass."""
    rows = []
    for name, method in methods.items():
        background = X_train if name == "gpe_train" else X_cal
        weight = mass_nontrivial = mass_violated = length = coverage = lift_bad = lift_seen = 0.0
        any_violated = False
        leaves_nontrivial = 0
        for leaf, (x, full_length) in leaves_paths.items():
            mass = truth.mass_of_leaf.get(leaf, 0.0)
            if full_length < 2:
                continue
            exp = leaf_rule(method, x, background)
            nontrivial = exp.complexity < full_length
            p = truth.precision(exp.rule.conditions, exp.prediction) if nontrivial else 1.0
            bad = p < TAU - TOLERANCE
            weight += mass
            length += mass * exp.complexity
            coverage += mass * (exp.coverage if exp.coverage == exp.coverage else 0.0)
            if nontrivial:
                mass_nontrivial += mass
                leaves_nontrivial += 1
                if bad:
                    mass_violated += mass
                    any_violated = True
                if name == "certified_lift":
                    lift_seen += mass
                    lift_bad += mass * (p - truth.base_rate(exp.prediction) < 0.02 - TOLERANCE)
        rows.append(dict(
            method=name,
            mass=weight,
            mass_nontrivial=mass_nontrivial,
            mass_violated=mass_violated,
            mean_length=length / weight if weight else float("nan"),
            mean_coverage=coverage / weight if weight else float("nan"),
            any_violated=any_violated,
            leaves_nontrivial=leaves_nontrivial,
            lift_mass_seen=lift_seen,
            lift_mass_bad=lift_bad,
        ))
    return rows


def prepare_leaves(tree, feature_names=None):
    """A representative instance and the simplified path length for every leaf."""
    out = {}
    for leaf, path in get_leaf_paths(tree, feature_names).items():
        x = representative_instance(tree, path)
        out[leaf] = (x, len(simplify_conditions([c for _, c in path])))
    return out


# ----------------------------------------------------------------------------
# Designs
# ----------------------------------------------------------------------------

WEIGHTS = np.array([1.0, 0.5, -0.5, 0.3, -0.3, 0.2, 0.0, 0.0])


def gaussian_data(rng, n, slope):
    X = rng.standard_normal((n, WEIGHTS.size))
    y = rng.random(n) < 1 / (1 + np.exp(-slope * (X @ WEIGHTS)))
    return X, y.astype(int)


def design_a(job):
    """Natural trees: one tree and one calibration set per seed."""
    seed, depth, slope, n_cal = job
    rng = np.random.default_rng([11, seed, depth, int(slope * 10), n_cal])
    X_tr, y_tr = gaussian_data(rng, n_cal, slope)
    tree = DecisionTreeClassifier(max_depth=depth, random_state=seed).fit(X_tr, y_tr)
    truth = BoxTruth(tree, ndtr, WEIGHTS.size)
    X_cal, _ = gaussian_data(rng, n_cal, slope)
    rows = evaluate(tree, truth, prepare_leaves(tree), make_methods(tree, X_cal, X_tr), X_cal, X_tr)
    return [dict(row, design="A", seed=seed, depth=depth, slope=slope, n_cal=n_cal, leaves=tree.get_n_leaves())
            for row in rows]


def design_b(job):
    """Fixed tree: redraw only the calibration set; record each leaf's violation frequency."""
    tree_seed, depth, slope, n_cal, n_reps = job
    rng = np.random.default_rng([22, tree_seed, depth, n_cal])
    X_tr, y_tr = gaussian_data(rng, 2000, slope)
    tree = DecisionTreeClassifier(max_depth=depth, random_state=tree_seed).fit(X_tr, y_tr)
    truth = BoxTruth(tree, ndtr, WEIGHTS.size)
    leaves = prepare_leaves(tree)
    names = ["gpe_cal", "wilson_none", "cp_k2_greedy", "cp_k2_exact",
             "certified_exact", "certified_greedy", "certified_layered", "certified_chain"]
    counts = {}
    for _ in range(n_reps):
        X_cal = rng.standard_normal((n_cal, WEIGHTS.size))
        methods = make_methods(tree, X_cal, X_tr, names)
        for name, method in methods.items():
            for leaf, (x, full_length) in leaves.items():
                if full_length < 2:
                    continue
                exp = leaf_rule(method, x, X_cal)
                record = counts.setdefault((name, leaf), dict(nontrivial=0, violated=0))
                if exp.complexity < full_length:
                    record["nontrivial"] += 1
                    record["violated"] += truth.precision(exp.rule.conditions, exp.prediction) < TAU - TOLERANCE
    return [
        dict(design="B", tree_seed=tree_seed, depth=depth, n_cal=n_cal, reps=n_reps, method=name, leaf=leaf,
             leaf_mass=truth.mass_of_leaf[leaf], **record)
        for (name, leaf), record in counts.items()
    ]


def uniform_cdf(values):
    return np.clip(values, 0.0, 1.0)


def adversarial_tree(k, q, allowed_false, seed):
    """
    A real sklearn tree in which class 1 means: at most allowed_false literals are false.

    Each literal x_j > 1 - q holds with probability q under independent uniform
    features. Dropping one literal costs little precision, dropping several costs
    more than tau allows, and the greedy search only sees noisy counts.
    """
    cells = np.array(np.meshgrid(*[[0.0, 1.0]] * k)).T.reshape(-1, k)
    gap = min(q, 1 - q) / 4
    X = (1 - q) + (cells * 2 - 1) * gap
    y = ((k - cells.sum(axis=1)) <= allowed_false).astype(int)
    return DecisionTreeClassifier(random_state=seed).fit(X, y)


def design_c(job):
    """Adversarial trees: the leaf with the longest path of class 1, many calibration sets."""
    k, q, allowed_false, n_cal, n_reps, seed = job
    rng = np.random.default_rng([33, k, int(q * 100), n_cal, seed])
    tree = adversarial_tree(k, q, allowed_false, seed)
    truth = BoxTruth(tree, uniform_cdf, k)
    leaves = prepare_leaves(tree)
    tree_ = tree.tree_
    candidates = [
        (length, leaf) for leaf, (_, length) in leaves.items()
        if tree.classes_[int(np.argmax(tree_.value[leaf][0]))] == 1
        and truth.mass_of_leaf[leaf] == max(
            truth.mass_of_leaf[other] for other in leaves
            if tree.classes_[int(np.argmax(tree_.value[other][0]))] == 1
        )
    ]
    leaf = max(candidates)[1]
    x, full_length = leaves[leaf]
    rows = {}
    names = ["gpe_cal", "wilson_none", "cp_k2_greedy", "cp_k2_exact",
             "certified_exact", "certified_greedy", "certified_layered", "certified_chain"]
    for _ in range(n_reps):
        X_cal = rng.random((n_cal, k))
        for name, method in make_methods(tree, X_cal, X_cal, names).items():
            exp = leaf_rule(method, x, X_cal)
            record = rows.setdefault(name, dict(nontrivial=0, violated=0, length=0))
            record["length"] += exp.complexity
            if exp.complexity < full_length:
                record["nontrivial"] += 1
                record["violated"] += truth.precision(exp.rule.conditions, exp.prediction) < TAU - TOLERANCE
    return [
        dict(design="C", k=k, q=q, allowed_false=allowed_false, n_cal=n_cal, reps=n_reps, seed=seed,
             full_length=full_length, method=name, **record)
        for name, record in rows.items()
    ]


CACHE_DIR = ROOT / "experiments" / ".cache"


def load_real(name):
    """Load a prepared table; prepare_real has written it before the workers start."""
    with np.load(CACHE_DIR / f"e1_{name}.npz") as data:
        return data["X"], data["y"]


def prepare_real(name):
    """Numeric tables only: ordinal-coded categories, median for missing values."""
    path = CACHE_DIR / f"e1_{name}.npz"
    if path.exists():
        return
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    docs = Path(os.environ.get("GPE_DOCS_DIR", ROOT / "docs"))
    if name == "credit_risk":
        df = pd.read_csv(docs / "credit_risk_dataset.csv")
        y = df.pop("loan_status").to_numpy().astype(int)
    else:
        import openml

        ids = {"magic": 1120, "adult": 1590, "bank": 1461, "taiwan": 42477}
        dataset = openml.datasets.get_dataset(ids[name], download_data=True)
        df, target, _, _ = dataset.get_data(target=dataset.default_target_attribute)
        y = pd.factorize(target)[0].astype(int)
    df = df.copy()
    for column in df.columns:
        if not pd.api.types.is_numeric_dtype(df[column]):
            df[column] = pd.factorize(df[column])[0].astype(float)
            df.loc[df[column] < 0, column] = np.nan
        df[column] = pd.to_numeric(df[column], errors="coerce").astype(float)
        df[column] = df[column].fillna(df[column].median())
    np.savez_compressed(path, X=df.to_numpy(dtype=np.float64), y=y)


def design_d(job):
    """Real data as the population: 30% trains the tree, the rest is P; sampling with replacement."""
    name, seed, depth, n_cal = job
    X, y = load_real(name)
    rng = np.random.default_rng([44, seed, depth, n_cal, sum(map(ord, name))])
    order = rng.permutation(len(X))
    split = int(0.3 * len(X))
    X_tr, y_tr = X[order[:split]], y[order[:split]]
    X_pop = X[order[split:]]
    tree = DecisionTreeClassifier(
        max_depth=depth, min_samples_leaf=5, class_weight="balanced", random_state=seed
    ).fit(X_tr, y_tr)
    truth = PopulationTruth(tree, X_pop)
    X_cal = X_pop[rng.integers(0, len(X_pop), n_cal)]
    methods = make_methods(tree, X_cal, X_tr)
    methods.pop("certified_lift")
    leaves = {leaf: item for leaf, item in prepare_leaves(tree).items() if leaf in truth.mass_of_leaf}
    rows = evaluate(tree, truth, leaves, methods, X_cal, X_tr)
    return [dict(row, design="D", dataset=name, seed=seed, depth=depth, n_cal=n_cal, leaves=tree.get_n_leaves())
            for row in rows]


def design_e(job):
    """Broken assumptions, reported next to the valid setting."""
    seed, depth, n_cal, setting = job
    slope = 1.0
    rng = np.random.default_rng([55, seed, depth, n_cal, sum(map(ord, setting))])
    X_tr, y_tr = gaussian_data(rng, n_cal, slope)
    tree = DecisionTreeClassifier(max_depth=depth, random_state=seed).fit(X_tr, y_tr)
    cdf = ndtr
    if setting == "calibrate_on_train":
        X_cal = X_tr
    else:
        X_cal, _ = gaussian_data(rng, n_cal, slope)
    if setting.startswith("shift"):
        size = float(setting.split("_")[1])
        offset = np.zeros(WEIGHTS.size)
        offset[:3] = size
        cdf = lambda values: ndtr(np.subtract(values, offset))
    truth = BoxTruth(tree, cdf, WEIGHTS.size)
    names = ["gpe_cal", "certified_exact", "certified_greedy"]
    rows = evaluate(tree, truth, prepare_leaves(tree), make_methods(tree, X_cal, X_tr, names), X_cal, X_tr)
    return [dict(row, design="E", setting=setting, seed=seed, depth=depth, n_cal=n_cal) for row in rows]


# ----------------------------------------------------------------------------
# Running
# ----------------------------------------------------------------------------

def jobs_for(design, quick=False):
    if design == "A":
        n_seeds = 4 if quick else 200
        return [
            (seed, depth, slope, n_cal)
            for seed in range(n_seeds)
            for depth, slope in ((6, 1.0), (8, 1.0), (8, 2.0), (12, 1.0))
            for n_cal in (500, 1000, 2000, 5000, 20000)
            if not (depth == 12 and n_cal == 20000 and seed >= n_seeds // 2)
        ]
    if design == "B":
        n_trees, reps = (2, 10) if quick else (20, 400)
        return [
            (tree_seed, depth, 1.0, n_cal, reps)
            for tree_seed in range(n_trees)
            for depth, n_cal in ((6, 2000), (8, 2000), (8, 20000))
            if not (n_cal == 20000 and tree_seed >= n_trees // 2)
        ]
    if design == "C":
        reps = 10 if quick else 2000
        configs = [
            (k, q, allowed, n_cal, reps, seed)
            for seed in range(1 if quick else 3)
            for k, q, allowed in ((6, 0.9, 1), (8, 0.9, 1), (10, 0.9, 1), (10, 0.95, 1), (10, 0.9, 2))
            for n_cal in (500, 1000, 2000, 5000, 20000)
        ]
        return configs
    if design == "D":
        n_seeds = 2 if quick else 100
        return [
            (name, seed, depth, n_cal)
            for name in ("credit_risk", "magic", "adult", "bank", "taiwan")
            for seed in range(n_seeds)
            for depth in (6, 10)
            for n_cal in (1000, 5000, 20000)
        ]
    if design == "E":
        n_seeds = 4 if quick else 200
        return [
            (seed, 8, 2000, setting)
            for seed in range(n_seeds)
            for setting in ("valid", "calibrate_on_train", "shift_0.25", "shift_0.5", "shift_1.0")
        ]
    raise ValueError(design)


RUNNERS = {"A": design_a, "B": design_b, "C": design_c, "D": design_d, "E": design_e}


def run_design(design, workers, quick):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    jobs = jobs_for(design, quick)
    started = time.time()
    if design == "D":
        for name in sorted({job[0] for job in jobs}):
            prepare_real(name)
    suffix = "_quick" if quick else ""
    # Slowest jobs first, so a progress line means something
    with Pool(workers) as pool:
        rows = []
        for i, part in enumerate(pool.imap_unordered(RUNNERS[design], jobs, chunksize=1), 1):
            rows.extend(part)
            if i % max(1, len(jobs) // 20) == 0:
                print(f"{design}: {i}/{len(jobs)} ({time.time() - started:.0f}s)", flush=True)
    pd.DataFrame(rows).to_csv(OUT_DIR / f"e1_{design}{suffix}.csv", index=False)
    print(f"{design}: done, {len(jobs)} jobs in {time.time() - started:.0f}s", flush=True)
    return time.time() - started


def write_environment(elapsed):
    import scipy
    import sklearn

    sha = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True
    ).stdout.strip()
    dirty = bool(subprocess.run(
        ["git", "status", "--porcelain", "gpe"], cwd=ROOT, capture_output=True, text=True
    ).stdout.strip())
    (OUT_DIR / "environment.json").write_text(json.dumps({
        "gpe": gpe.__version__, "git_sha": sha, "gpe_dir_dirty": dirty,
        "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
        "sklearn": sklearn.__version__, "pandas": pd.__version__,
        "machine": platform.platform(), "tau": TAU, "delta": DELTA, "seconds": elapsed,
    }, indent=2))


def cluster_ci(values, rng, n_boot=2000):
    values = np.asarray(values, dtype=float)
    if len(values) == 0:
        return float("nan"), float("nan")
    picks = rng.integers(0, len(values), (n_boot, len(values)))
    means = values[picks].mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def summarize_runs(df, keys):
    """Mass-weighted shares per group; intervals by bootstrap over independent runs."""
    rng = np.random.default_rng(0)
    rows = []
    for group, part in df.groupby(keys, sort=True):
        group = group if isinstance(group, tuple) else (group,)
        share_violated = part["mass_violated"] / part["mass"].clip(lower=1e-300)
        share_nontrivial = part["mass_nontrivial"] / part["mass"].clip(lower=1e-300)
        low, high = cluster_ci(share_violated, rng)
        nontrivial_total = part["mass_nontrivial"].sum()
        rows.append(dict(
            zip(keys, group),
            runs=len(part),
            violated=share_violated.mean(),
            violated_low=low,
            violated_high=high,
            violated_given_nontrivial=part["mass_violated"].sum() / nontrivial_total if nontrivial_total else float("nan"),
            nontrivial=share_nontrivial.mean(),
            mean_length=part["mean_length"].mean(),
            mean_coverage=part["mean_coverage"].mean(),
            tree_with_violation=part["any_violated"].mean(),
        ))
    return pd.DataFrame(rows)


def report():
    tables = {}
    path = OUT_DIR / "e1_A.csv"
    if path.exists():
        tables["A"] = summarize_runs(pd.read_csv(path), ["depth", "slope", "n_cal", "method"])
    path = OUT_DIR / "e1_D.csv"
    if path.exists():
        tables["D"] = summarize_runs(pd.read_csv(path), ["dataset", "depth", "n_cal", "method"])
    path = OUT_DIR / "e1_E.csv"
    if path.exists():
        tables["E"] = summarize_runs(pd.read_csv(path), ["setting", "method"])
    path = OUT_DIR / "e1_C.csv"
    if path.exists():
        df = pd.read_csv(path)
        grouped = df.groupby(["k", "q", "allowed_false", "n_cal", "method"], as_index=False)[
            ["reps", "nontrivial", "violated", "length"]
        ].sum()
        grouped["violated_rate"] = grouped["violated"] / grouped["reps"]
        grouped["nontrivial_rate"] = grouped["nontrivial"] / grouped["reps"]
        grouped["mean_length"] = grouped["length"] / grouped["reps"]
        tables["C"] = grouped.drop(columns=["length"])
    path = OUT_DIR / "e1_B.csv"
    if path.exists():
        df = pd.read_csv(path)
        df["rate"] = df["violated"] / df["reps"]
        rows = []
        for (method, n_cal), part in df.groupby(["method", "n_cal"]):
            pvalues = [
                binomtest(int(v), int(r), DELTA, alternative="greater").pvalue
                for v, r in zip(part["violated"], part["reps"])
            ]
            order = np.sort(pvalues)
            # Holm over all (tree, leaf) pairs of this method
            holm = np.maximum.accumulate(order * (len(order) - np.arange(len(order))))
            rows.append(dict(
                method=method, n_cal=n_cal, pairs=len(part),
                pairs_with_nontrivial=int((part["nontrivial"] > 0).sum()),
                mean_rate=part["rate"].mean(),
                max_rate=part["rate"].max(),
                pairs_above_delta=int((part["rate"] > DELTA).sum()),
                pairs_above_delta_holm=int((holm < 0.05).sum()),
                reps=int(part["reps"].iloc[0]),
            ))
        tables["B"] = pd.DataFrame(rows)
    for name, table in tables.items():
        table.to_csv(OUT_DIR / f"summary_{name}.csv", index=False, float_format="%.5f")
        print(f"\n== {name}\n{table.to_string(index=False, float_format=lambda v: f'{v:.4f}')}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("what", choices=["A", "B", "C", "D", "E", "all", "report"])
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--quick", action="store_true", help="Small run to check the code")
    args = parser.parse_args()
    warnings.filterwarnings("ignore", category=UserWarning)
    if args.what == "report":
        report()
        return
    total = 0.0
    for design in ("A", "B", "C", "D", "E") if args.what == "all" else (args.what,):
        total += run_design(design, args.workers, args.quick)
    if not args.quick:
        write_environment(total)


if __name__ == "__main__":
    main()
