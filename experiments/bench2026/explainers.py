"""
All methods behind one interface: explain(x) -> (literals, features, status).

literals: list of Condition or None for an attribution method.
features: the features the method names, in its order of importance.

Competitors are implemented from their publications; differences are stated here,
and tests/test_bench_engine.py checks the formal ones against brute force.
"""

import sys
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.stats import beta

from gpe import CertifiedGPE, GPEEnsemble, GPEExplainer
from gpe.explanation import Condition, Rule
from gpe.novel_methods import GPEInformationTheoretic
from gpe.tree_utils import simplify_conditions

TAU = 0.95
DELTA = 0.05


class WilsonGPE(CertifiedGPE):
    """GPE-Core with a one-sided lower bound in place of the point estimate; no family correction."""

    def __init__(self, tree, X_background):
        super().__init__(tree, X_background, min_precision=TAU, delta=DELTA, search="greedy", interval="wilson")

    def _level_function(self, k, budget, family_total, n_leaves):
        return lambda size: budget


class TreeBoxes:
    """The boxes of a fitted tree and exact computations over them."""

    def __init__(self, tree):
        self.tree = tree
        self.n_features = tree.n_features_in_
        tree_ = tree.tree_
        lows, highs, leaves = [], [], []
        stack = [(0, np.full(self.n_features, -np.inf), np.full(self.n_features, np.inf))]
        while stack:
            node, low, high = stack.pop()
            left, right = tree_.children_left[node], tree_.children_right[node]
            if left == right:
                lows.append(low)
                highs.append(high)
                leaves.append(node)
                continue
            j, t = tree_.feature[node], tree_.threshold[node]
            left_high = high.copy()
            left_high[j] = min(high[j], t)
            right_low = low.copy()
            right_low[j] = max(low[j], t)
            stack.append((left, low, left_high))
            stack.append((right, right_low, high))
        self.low, self.high = np.array(lows), np.array(highs)
        self.leaf_class = tree.classes_[np.argmax(tree_.value[leaves, 0, :], axis=1)]

    def region(self, literals):
        low = np.full(self.n_features, -np.inf)
        high = np.full(self.n_features, np.inf)
        for cond in literals:
            if cond.operator in (">", ">="):
                low[cond.feature_index] = max(low[cond.feature_index], cond.threshold)
            else:
                high[cond.feature_index] = min(high[cond.feature_index], cond.threshold)
        return low, high

    def is_sufficient(self, literals, c):
        """Weak AXp: every leaf meeting the rule's box predicts c, over all of R^d."""
        low, high = self.region(literals)
        meets = np.all(np.maximum(self.low, low) < np.minimum(self.high, high), axis=1)
        return bool(np.all(self.leaf_class[meets] == c))

    def is_minimal(self, literals, c):
        """Sufficient, and sufficient for no set with one feature's literals removed (m-subset of Izza)."""
        if not self.is_sufficient(literals, c):
            return False
        features = {cond.feature_index for cond in literals}
        return not any(
            self.is_sufficient([q for q in literals if q.feature_index != j], c) for j in features
        )

    def uniform_precision(self, literals, c, range_low, range_high):
        """
        Exact precision when features are independent and uniform over [range_low, range_high].

        This is the measure of Izza et al. (2023) carried over to numeric features:
        they use uniform distributions over feature domains. NaN when the rule's box
        has no mass under it.
        """
        low, high = self.region(literals)
        width = np.where(range_high > range_low, range_high - range_low, 1.0)

        def mass(lo, hi):
            lo_, hi_ = np.maximum(lo, range_low), np.minimum(hi, range_high)
            share = np.clip(hi_ - lo_, 0.0, None) / width
            # A constant feature is a point mass: it sits inside the box or it does not
            constant = range_high <= range_low
            inside = (lo < range_low) & (range_low <= hi)
            return np.where(constant, inside.astype(float), share)

        region = float(np.prod(mass(low, high)))
        if region <= 0:
            return float("nan")
        pick = self.leaf_class == c
        lows = np.maximum(self.low[pick], low)
        highs = np.minimum(self.high[pick], high)
        inside = 0.0
        for lo, hi in zip(lows, highs):
            inside += float(np.prod(mass(lo, hi)))
        return min(1.0, inside / region)


def path_literals(tree, x, simplify=True):
    from gpe.tree_utils import get_decision_path

    rule = get_decision_path(tree, x)
    return simplify_conditions(rule.conditions) if simplify else rule.conditions


def literals_of_features(literals, features):
    return [cond for cond in literals if cond.feature_index in features]


def axp(tree, boxes, x, c):
    """
    An abductive explanation: a subset-minimal set of features that fixes the class.

    Polynomial for a single tree (Izza et al., 2020): drop a feature's literals
    whenever every leaf reachable afterwards still predicts c.
    """
    literals = path_literals(tree, x)
    kept = sorted({cond.feature_index for cond in literals})
    for j in list(kept):
        trial = [f for f in kept if f != j]
        if boxes.is_sufficient(literals_of_features(literals, trial), c):
            kept = trial
    return literals_of_features(literals, kept)


def lmpaxp(tree, boxes, x, c, measure, tau=TAU, start=None):
    """
    Locally minimal probabilistic AXp (Izza et al., 2023/2024), for numeric features.

    Starts from an AXp and deletes the feature whose removal keeps precision highest,
    while it stays at tau or above, as delete() in the authors' code does
    (izzayacine/praxp, src/lmpxp.py). The unit is the feature, as in their work.
    measure maps literals to precision.

    Two differences from their code: theirs stops right after a deletion that lands
    exactly on tau, this one goes on, because local minimality asks for it; and at
    least one feature is always kept. Their measure counts over discretised domains;
    numeric features here use the exact uniform measure over the observed range.
    """
    literals = axp(tree, boxes, x, c) if start is None else start
    kept = sorted({cond.feature_index for cond in literals})
    while len(kept) > 1:
        best, best_p = None, -1.0
        for j in kept:
            trial = [f for f in kept if f != j]
            p = measure(literals_of_features(literals, trial))
            if p == p and p >= tau and p > best_p:
                best, best_p = j, p
        if best is None:
            break
        kept.remove(best)
    return literals_of_features(literals, kept)


@lru_cache(maxsize=4096)
def _pessimistic_rate(errors, n, cf=0.25):
    """Upper limit of the error rate at confidence cf (C4.5, Quinlan 1987, 1993)."""
    if n == 0:
        return 1.0
    if errors >= n:
        return 1.0
    return float(beta.ppf(1 - cf, errors + 1, n - errors))


def c45_rule(tree, x, c, X_train, y_train):
    """
    C4.5rules-style pruning on the training labels: drop the literal whose removal
    gives the lowest pessimistic error, while it is no worse than the current one.
    Rule ordering and class defaults of the full C4.5rules are not applicable here.
    """
    literals = list(path_literals(tree, x))
    masks = [Rule(conditions=[cond]).evaluate_batch(X_train) for cond in literals]
    agree = y_train == c

    def rate(indices):
        if indices:
            region = np.logical_and.reduce([masks[i] for i in indices])
        else:
            region = np.ones(len(y_train), dtype=bool)
        n = int(region.sum())
        return _pessimistic_rate(n - int((region & agree).sum()), n)

    kept = list(range(len(literals)))
    current = rate(kept)
    while len(kept) > 1:
        scored = [(rate([k for k in kept if k != i]), i) for i in kept]
        best_rate, best = min(scored)
        if best_rate > current:
            break
        kept.remove(best)
        current = best_rate
    return [literals[i] for i in kept]


class TreeMethods:
    """Deterministic methods for a single tree: each depends on x only through its leaf."""

    NAMES = (
        "full_path", "gpe_core", "gpe_it", "gpe_wilson", "certified_exact", "certified_chain",
        "gpe_feature_unit", "axp", "lmpaxp_uniform", "lmpaxp_empirical", "c45rules",
        "pyxai_sufficient", "pyxai_minimal",
    )
    # PyXAI reasons may use nodes off the path of x, so these are not cached by leaf
    NOT_BY_LEAF = ("pyxai_sufficient", "pyxai_minimal")

    def __init__(self, tree, X_background, X_train, y_train):
        self.tree = tree
        self.boxes = TreeBoxes(tree)
        self.B = X_background
        self.X_train, self.y_train = X_train, y_train
        self.B_pred = tree.predict(X_background)
        self.range_low = np.min(X_background, axis=0)
        self.range_high = np.max(X_background, axis=0)
        self.core = GPEExplainer(tree, min_precision=TAU)
        self.it = GPEInformationTheoretic(tree, min_precision=TAU)
        self.exact = CertifiedGPE(tree, X_background, min_precision=TAU, delta=DELTA)
        self.chain = CertifiedGPE(tree, X_background, min_precision=TAU, delta=DELTA, alpha_scheme="chain")
        self.wilson = WilsonGPE(tree, X_background)
        self.pyxai = PyXAI(tree, X_background)

    def empirical_precision(self, literals, c):
        mask = Rule(conditions=list(literals)).evaluate_batch(self.B)
        return float((self.B_pred[mask] == c).mean()) if mask.any() else float("nan")

    def explain(self, name, x, c):
        if name == "full_path":
            return path_literals(self.tree, x)
        if name == "gpe_core":
            return self.core.explain(x, self.B).rule.conditions
        if name == "gpe_it":
            return self.it.explain(x, self.B).rule.conditions
        if name == "certified_exact":
            return self.exact._explain_leaf(x).rule.conditions
        if name == "certified_chain":
            return self.chain._explain_leaf(x).rule.conditions
        if name == "gpe_wilson":
            return self.wilson._explain_leaf(x).rule.conditions
        if name == "gpe_feature_unit":
            # Ablation: GPE's search and measure, LmPAXp's unit of deletion
            return lmpaxp(self.tree, self.boxes, x, c, lambda lits: self.empirical_precision(lits, c),
                          start=path_literals(self.tree, x))
        if name == "pyxai_sufficient":
            return self.pyxai.reason(x, "sufficient")
        if name == "pyxai_minimal":
            return self.pyxai.reason(x, "minimal")
        if name == "axp":
            return axp(self.tree, self.boxes, x, c)
        if name == "lmpaxp_uniform":
            measure = lambda lits: self.boxes.uniform_precision(lits, c, self.range_low, self.range_high)
            return lmpaxp(self.tree, self.boxes, x, c, measure)
        if name == "lmpaxp_empirical":
            return lmpaxp(self.tree, self.boxes, x, c, lambda lits: self.empirical_precision(lits, c))
        if name == "c45rules":
            return c45_rule(self.tree, x, c, self.X_train, self.y_train)
        raise ValueError(name)


class ForestMethods:
    """Deterministic rule methods for a forest. Rules depend on all trees' leaves."""

    NAMES = ("gpe_ensemble", "ensemble_candidates", "pyxai_majoritary")
    NOT_BY_LEAF = NAMES

    def __init__(self, forest, X_background):
        self.explainer = GPEEnsemble(forest, min_precision=TAU)
        self.pyxai = PyXAI(forest, X_background)
        self.B = X_background

    def explain(self, name, x, c):
        if name == "pyxai_majoritary":
            return self.pyxai.reason(x, "majoritary")
        exp = self.explainer.explain(x, self.B)
        return exp.rule.conditions if name == "gpe_ensemble" else exp.original_rule.conditions


class EmptyReason(Exception):
    """PyXAI returned no reason for an instance that has one."""


class PyXAI:
    """PyXAI 2.0.1 through its sklearn import. What it returns is checked by our own metrics."""

    OPERATORS = {"GT": ">", "GE": ">=", "LT": "<", "LE": "<="}
    TIME_LIMIT = 10

    def __init__(self, model, X_background):
        # pyxai reads sys.argv on import and treats our flags as its own
        argv, sys.argv = sys.argv, sys.argv[:1]
        try:
            from pyxai import Explaining, Learning, Tools
        finally:
            sys.argv = argv
        Tools.set_verbose(0)
        self.explaining = Explaining
        names = [f"f{i}" for i in range(X_background.shape[1])]
        frame = pd.DataFrame(X_background, columns=names).assign(label=model.predict(X_background))
        _, self.model = Learning.ModelIO.import_models(model, frame)

    def reason(self, x, kind):
        """The reason as literals; TimeoutError when PyXAI gave up within its limit."""
        explainer = self.explaining.initialize(self.model, instance=x)
        if kind == "sufficient":
            found = explainer.sufficient_reason(n=1)
        elif kind == "minimal":
            found = explainer.minimal_sufficient_reason(n=1, time_limit=self.TIME_LIMIT)
        else:
            found = explainer.majoritary_reason(n=1, n_iterations=1)
        if explainer.elapsed_time == self.explaining.TIMEOUT:
            raise TimeoutError(kind)
        # minimal_sufficient_reason gives () on some instances that have several reasons,
        # and PyXAI's own is_sufficient_reason rejects it. Seen on macOS; kept as a failure.
        if found is None or (kind == "minimal" and len(found) == 0):
            raise EmptyReason(kind)
        return self._literals(explainer, found)

    def _literals(self, explainer, found):
        literals = []
        features = explainer.to_features(found, eliminate_redundant_features=True, details=True)
        for name, conditions in features.items():
            for item in conditions:
                operator = self.OPERATORS[item["operator_sign_considered"].name]
                literals.append(Condition(int(name[1:]), name, operator, float(item["threshold"])))
        return literals


class Stochastic:
    """LIME, Anchors and TreeSHAP, built once per model; k is fixed per instance."""

    def __init__(self, model, X_background, feature_names):
        self.model = model
        self.B = X_background
        self.names = [f"f{i}" for i in range(X_background.shape[1])]
        self.feature_names = feature_names
        self._lime = self._anchors = self._shap = None

    def lime(self, x, k, seed=0):
        """Rule from the quartile bins of the top k features; k comes from GPE's rule."""
        from baselines import LIMEWrapper

        if self._lime is None:
            self._lime = LIMEWrapper(self.model, self.B, feature_names=self.names, n_features=k)
        wrapper = self._lime
        wrapper.n_features = k
        wrapper.explainer.random_state = np.random.RandomState(seed)
        np.random.seed(seed)
        exp = wrapper.explain(x, num_samples=5000)
        features = []
        for cond in exp.rule.conditions:
            if cond.feature_index not in features:
                features.append(cond.feature_index)
        return exp.rule.conditions, features

    def anchors(self, x, seed=0):
        from baselines import AnchorsWrapper

        if self._anchors is None:
            self._anchors = AnchorsWrapper(self.model, self.B, feature_names=self.names, threshold=TAU)
        np.random.seed(seed)
        exp = self._anchors.explain(x)
        features = []
        for cond in exp.rule.conditions:
            if cond.feature_index not in features:
                features.append(cond.feature_index)
        return exp.rule.conditions, features

    def shap_top(self, x, k):
        """TreeSHAP, path-dependent: attribution only, so it has no rule."""
        if self._shap is None:
            import shap

            self._shap = shap.TreeExplainer(self.model, feature_perturbation="tree_path_dependent")
        values = self._shap.shap_values(x.reshape(1, -1))
        c = self.model.predict(x.reshape(1, -1))[0]
        index = int(np.flatnonzero(self.model.classes_ == c)[0])
        values = np.asarray(values[index])[0] if isinstance(values, list) else np.asarray(values)[0]
        if values.ndim == 2:
            values = values[:, index]
        order = np.argsort(-np.abs(values), kind="stable")
        return None, [int(j) for j in order[:k] if abs(values[j]) > 1e-12]
