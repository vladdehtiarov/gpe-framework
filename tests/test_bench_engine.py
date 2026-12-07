"""The benchmark's own implementations of competitors and metrics, checked independently."""

import itertools

import numpy as np
import pandas as pd
import pytest
from sklearn.tree import DecisionTreeClassifier

from experiments.bench2026.data import Preprocessor, model_quality, pick_instances, split
from experiments.bench2026.explainers import (
    EmptyReason,
    TAU,
    TreeBoxes,
    TreeMethods,
    axp,
    c45_rule,
    lmpaxp,
    literals_of_features,
    path_literals,
)
from experiments.bench2026.run import Evaluator, jaccard, wilson
from gpe.explanation import Condition, Rule


@pytest.fixture(scope="module")
def small_tree():
    """Few features and shallow, so sufficiency can be checked by enumeration."""
    rng = np.random.default_rng(0)
    X = rng.uniform(0, 1, size=(1500, 4))
    y = (((X[:, 0] > 0.5) & (X[:, 1] < 0.6)) | (X[:, 2] > 0.8)).astype(int)
    tree = DecisionTreeClassifier(max_depth=5, random_state=0).fit(X[:1000], y[:1000])
    return tree, X[:1000], y[:1000], X[1000:]


def grid_points(tree):
    """One point per cell of the threshold grid: every region of the tree is represented."""
    tree_ = tree.tree_
    values = []
    for j in range(tree.n_features_in_):
        cuts = sorted(set(tree_.threshold[tree_.feature == j].tolist()))
        edges = [-1.0] + cuts + [2.0]
        values.append([(a + b) / 2 for a, b in zip(edges[:-1], edges[1:])])
    return np.array(list(itertools.product(*values)))


def brute_sufficient(tree, grid, pred, literals, c):
    mask = Rule(conditions=list(literals)).evaluate_batch(grid)
    return bool(np.all(pred[mask] == c))


class TestFormal:
    def test_sufficiency_matches_brute_force(self, small_tree):
        tree, _, _, X_te = small_tree
        boxes = TreeBoxes(tree)
        grid = grid_points(tree)
        pred = tree.predict(grid)
        for x in X_te[:60]:
            c = tree.predict(x.reshape(1, -1))[0]
            literals = path_literals(tree, x)
            for size in range(len(literals) + 1):
                for subset in itertools.combinations(literals, size):
                    assert boxes.is_sufficient(list(subset), c) == brute_sufficient(
                        tree, grid, pred, subset, c
                    )

    def test_axp_is_sufficient_and_subset_minimal(self, small_tree):
        tree, _, _, X_te = small_tree
        boxes = TreeBoxes(tree)
        grid = grid_points(tree)
        pred = tree.predict(grid)
        for x in X_te[:150]:
            c = tree.predict(x.reshape(1, -1))[0]
            literals = axp(tree, boxes, x, c)
            assert brute_sufficient(tree, grid, pred, literals, c)
            assert Rule(conditions=literals).evaluate(x)
            features = {cond.feature_index for cond in literals}
            for j in features:
                assert not brute_sufficient(tree, grid, pred, [q for q in literals if q.feature_index != j], c)

    def test_uniform_precision_matches_monte_carlo(self, small_tree):
        tree, X_tr, _, X_te = small_tree
        boxes = TreeBoxes(tree)
        low, high = X_tr.min(axis=0), X_tr.max(axis=0)
        rng = np.random.default_rng(1)
        Z = rng.uniform(low, high, size=(800_000, 4))
        pred = tree.predict(Z)
        checked = 0
        for x in X_te[:40]:
            c = tree.predict(x.reshape(1, -1))[0]
            literals = path_literals(tree, x)[:2]
            mask = Rule(conditions=literals).evaluate_batch(Z)
            if mask.sum() < 5000:
                continue
            sampled = (pred[mask] == c).mean()
            se = np.sqrt(max(sampled * (1 - sampled), 1e-6) / mask.sum())
            assert boxes.uniform_precision(literals, c, low, high) == pytest.approx(sampled, abs=5 * se + 2e-4)
            checked += 1
        assert checked >= 10

    def test_uniform_precision_of_constant_feature(self):
        X = np.column_stack([np.zeros(200), np.linspace(0, 1, 200)])
        y = (X[:, 1] > 0.5).astype(int)
        tree = DecisionTreeClassifier(max_depth=1, random_state=0).fit(X, y)
        boxes = TreeBoxes(tree)
        low, high = X.min(axis=0), X.max(axis=0)
        inside = [Condition(0, "a", "<=", 0.5), Condition(1, "b", ">", 0.5)]
        assert boxes.uniform_precision(inside, 1, low, high) == pytest.approx(1.0, abs=1e-6)
        assert np.isnan(boxes.uniform_precision([Condition(0, "a", ">", 0.5)], 1, low, high))

    def test_lmpaxp_stays_at_tau_and_cannot_drop_more(self, small_tree):
        pytest.importorskip("pyxai")
        tree, X_tr, _, X_te = small_tree
        methods = TreeMethods(tree, X_tr, X_tr, tree.predict(X_tr))
        low, high = methods.range_low, methods.range_high
        boxes = methods.boxes
        for x in X_te[:50]:
            c = tree.predict(x.reshape(1, -1))[0]
            measure = lambda lits: boxes.uniform_precision(lits, c, low, high)
            literals = lmpaxp(tree, boxes, x, c, measure)
            assert measure(literals) >= TAU - 1e-12
            features = sorted({q.feature_index for q in literals})
            if len(features) > 1:
                for j in features:
                    p = measure(literals_of_features(literals, [f for f in features if f != j]))
                    assert not (p >= TAU)

    def test_lmpaxp_at_tau_one_is_axp_length(self, small_tree):
        tree, _, _, X_te = small_tree
        boxes = TreeBoxes(tree)
        low, high = X_te.min(axis=0), X_te.max(axis=0)
        for x in X_te[:50]:
            c = tree.predict(x.reshape(1, -1))[0]
            exact = lmpaxp(tree, boxes, x, c, lambda lits: 0.0, tau=1.0)
            assert exact == axp(tree, boxes, x, c)


class TestAblationAndWilson:
    def test_feature_unit_stays_at_tau_on_the_background(self, small_tree):
        pytest.importorskip("pyxai")
        tree, X_tr, y_tr, X_te = small_tree
        methods = TreeMethods(tree, X_tr, X_tr, y_tr)
        for x in X_te[:50]:
            c = tree.predict(x.reshape(1, -1))[0]
            literals = methods.explain("gpe_feature_unit", x, c)
            assert Rule(conditions=literals).evaluate(x)
            p = methods.empirical_precision(literals, c)
            assert p >= TAU or len({q.feature_index for q in literals}) == 1 or len(literals) == len(path_literals(tree, x))

    def test_minimal_matches_brute_force(self, small_tree):
        tree, _, _, X_te = small_tree
        boxes = TreeBoxes(tree)
        grid = grid_points(tree)
        pred = tree.predict(grid)
        for x in X_te[:100]:
            c = tree.predict(x.reshape(1, -1))[0]
            literals = path_literals(tree, x)
            features = {q.feature_index for q in literals}
            expected = brute_sufficient(tree, grid, pred, literals, c) and not any(
                brute_sufficient(tree, grid, pred, [q for q in literals if q.feature_index != j], c) for j in features
            )
            assert boxes.is_minimal(literals, c) == expected
            assert boxes.is_minimal(axp(tree, boxes, x, c), c)

    def test_wilson_variant_is_between_core_and_certified(self, small_tree):
        pytest.importorskip("pyxai")
        tree, X_tr, y_tr, X_te = small_tree
        methods = TreeMethods(tree, X_tr, X_tr, y_tr)
        lengths = dict(core=0, wilson=0, certified=0)
        for x in X_te[:100]:
            c = tree.predict(x.reshape(1, -1))[0]
            lengths["core"] += len(methods.explain("gpe_core", x, c))
            lengths["wilson"] += len(methods.explain("gpe_wilson", x, c))
            lengths["certified"] += len(methods.explain("certified_exact", x, c))
        assert lengths["core"] <= lengths["wilson"] <= lengths["certified"] + 5


class TestPyXAI:
    """The adapter must hand over the literals PyXAI really returned."""

    def test_sufficient_reason_reads_back_as_a_valid_rule(self, small_tree):
        pytest.importorskip("pyxai")
        tree, X_tr, y_tr, X_te = small_tree
        methods = TreeMethods(tree, X_tr, X_tr, y_tr)
        grid = grid_points(tree)
        pred = tree.predict(grid)
        for x in X_te[:60]:
            c = tree.predict(x.reshape(1, -1))[0]
            literals = methods.explain("pyxai_sufficient", x, c)
            assert Rule(conditions=literals).evaluate(x)
            assert brute_sufficient(tree, grid, pred, literals, c)
            assert methods.boxes.is_sufficient(literals, c)

    def test_minimal_reason_is_no_longer_than_sufficient(self, small_tree):
        pytest.importorskip("pyxai")
        tree, X_tr, y_tr, X_te = small_tree
        methods = TreeMethods(tree, X_tr, X_tr, y_tr)
        answered = 0
        for x in X_te[:40]:
            c = tree.predict(x.reshape(1, -1))[0]
            try:
                short = methods.explain("pyxai_minimal", x, c)
            except EmptyReason:
                continue
            answered += 1
            assert methods.boxes.is_sufficient(short, c)
            # Minimal in PyXAI's binary literals, one per threshold of the tree, not in features:
            # "f2 > 0.796" is two literals (f2 > 0.791, f2 > 0.796), so it ties with {f2 > 0.791, f3 <= 0.310},
            # and the minimal reason may have more features than the sufficient one (seen on Linux).
            explainer = methods.pyxai.explaining.initialize(methods.pyxai.model, instance=x)
            minimal = explainer.minimal_sufficient_reason(n=1, time_limit=methods.pyxai.TIME_LIMIT)
            if minimal:
                assert len(minimal) <= len(explainer.sufficient_reason(n=1))
        assert answered >= 20


class TestC45:
    def test_rule_is_on_the_path_and_true_on_x(self, small_tree):
        tree, X_tr, y_tr, X_te = small_tree
        for x in X_te[:50]:
            c = tree.predict(x.reshape(1, -1))[0]
            literals = c45_rule(tree, x, c, X_tr, y_tr)
            assert 1 <= len(literals) <= len(path_literals(tree, x))
            assert all(q in path_literals(tree, x) for q in literals)
            assert Rule(conditions=literals).evaluate(x)

    def test_pessimistic_rate_is_the_exact_binomial_limit(self):
        """C4.5's own code uses a normal approximation for errors >= 1; this benchmark does not."""
        from scipy.stats import binom

        from experiments.bench2026.explainers import _pessimistic_rate

        assert _pessimistic_rate(0, 6) == pytest.approx(1 - 0.25 ** (1 / 6))
        for errors, n in ((1, 16), (3, 50), (10, 400)):
            assert binom.cdf(errors, n, _pessimistic_rate(errors, n)) == pytest.approx(0.25)


class TestData:
    def test_loading_a_local_table_never_writes_to_its_source(self, tmp_path, monkeypatch):
        """A rebound variable once sent the cache write onto the source CSV."""
        import experiments.bench2026.data as data

        source = tmp_path / "docs" / "credit_risk_dataset.csv"
        source.parent.mkdir()
        pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0], "loan_status": [0, 0, 0, 1]}).to_csv(source, index=False)
        before = source.read_bytes()
        monkeypatch.setenv("GPE_DOCS_DIR", str(source.parent))
        monkeypatch.setattr(data, "CACHE_DIR", tmp_path / "cache")
        X, y = data.load_table("credit-risk")
        assert source.read_bytes() == before
        assert (tmp_path / "cache" / "credit-risk.pkl").exists()
        assert y.tolist() == [0, 0, 0, 1] and data.load_table("credit-risk")[1].tolist() == [0, 0, 0, 1]

    def test_preprocessor_learns_only_from_training_rows(self):
        train = pd.DataFrame({"a": [1.0, np.nan, 3.0], "b": ["x", "y", None]})
        test = pd.DataFrame({"a": [np.nan, 100.0], "b": ["new", "x"]})
        pre = Preprocessor().fit(train)
        out = pre.transform(test)
        assert pre.names == ["a", "b=x", "b=y"]
        assert out[0, 0] == 2.0  # median of training rows, not of test rows
        assert out[0].tolist() == [2.0, 0.0, 0.0]  # an unseen level sets no column
        assert out[1].tolist() == [100.0, 1.0, 0.0]

    def test_many_levels_use_training_frequency(self):
        train = pd.DataFrame({"c": [f"l{i % 13}" for i in range(26)]})
        pre = Preprocessor().fit(train)
        out = pre.transform(pd.DataFrame({"c": ["l1", "unseen"]}))
        assert out[0, 0] == pytest.approx(2 / 26)
        assert out[1, 0] == 0.0

    def test_split_is_a_stratified_partition(self):
        y = np.array([0] * 900 + [1] * 100)
        X = pd.DataFrame({"a": np.arange(1000.0)})
        train, background, evaluation = split(X, y, 0)
        assert len(set(train) | set(background) | set(evaluation)) == 1000
        assert not (set(train) & set(background)) and not (set(train) & set(evaluation))
        assert len(train) == 500 and len(background) == 250  # below 5000 rows: 50/25/25
        assert y[evaluation].mean() == pytest.approx(0.1, abs=0.01)

    def test_instances_are_balanced_by_predicted_class(self):
        pred = np.array([0] * 500 + [1] * 30)
        rows = pick_instances(pred, seed=0)
        assert (pred[rows] == 0).sum() == 100 and (pred[rows] == 1).sum() == 30
        assert np.array_equal(rows, pick_instances(pred, seed=0))

    def test_gate_rejects_a_constant_model(self):
        X = np.random.default_rng(0).normal(size=(400, 2))
        y = np.array([0] * 380 + [1] * 20)
        model = DecisionTreeClassifier(max_depth=1, min_samples_leaf=200, random_state=0).fit(X, y)
        assert not model_quality(model, X, y)["gate_passed"]


class TestMetrics:
    def test_wilson(self):
        low, high = wilson(95, 100)
        assert low == pytest.approx(0.8882, abs=1e-3) and high == pytest.approx(0.9785, abs=1e-3)
        assert all(np.isnan(v) for v in wilson(0, 0))

    def test_jaccard(self):
        assert jaccard([], []) == 1.0 and jaccard([1, 2], [2, 3]) == pytest.approx(1 / 3)

    def test_held_out_numbers_exclude_the_explained_row(self, small_tree):
        tree, X_tr, _, X_te = small_tree
        evaluator = Evaluator(tree, X_te, X_tr, TreeBoxes(tree), 0)
        x = X_te[3]
        c = tree.predict(x.reshape(1, -1))[0]
        literals = path_literals(tree, x)
        out = evaluator.rule_numbers(literals, 3, x, c)
        region = Rule(conditions=literals).evaluate_batch(X_te)
        assert out["support_E"] == region.sum() - 1
        assert out["true_on_x"] and out["sufficient"]
        assert out["precision_E"] == 1.0 or out["support_E"] == 0

    def test_empty_rule_is_the_base_rate(self, small_tree):
        tree, X_tr, _, X_te = small_tree
        evaluator = Evaluator(tree, X_te, X_tr, TreeBoxes(tree), 0)
        c = tree.predict(X_te[:1])[0]
        out = evaluator.rule_numbers([], 0, X_te[0], c)
        assert out["empty"] and out["support_E"] == len(X_te) - 1
        assert out["additive_lift"] == pytest.approx(0.0, abs=0.01)

    def test_feature_sufficiency_is_one_for_all_features(self, small_tree):
        tree, X_tr, _, X_te = small_tree
        evaluator = Evaluator(tree, X_te, X_tr, TreeBoxes(tree), 0)
        c = tree.predict(X_te[:1])[0]
        assert evaluator.feature_set_sufficiency([0, 1, 2, 3], X_te[0], c) == 1.0
        none = evaluator.feature_set_sufficiency([], X_te[0], c)
        assert none == pytest.approx((evaluator.model.predict(evaluator.rows_for_sufficiency) == c).mean())
