"""The E1 numbers are only as good as its ground truth and its copies of the methods."""

import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.special import ndtr
from sklearn.tree import DecisionTreeClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "experiments"))

from e1_simulation import (  # noqa: E402
    BoxTruth,
    CachedGPE,
    PopulationTruth,
    UncorrectedGPE,
    WEIGHTS,
    adversarial_tree,
    gaussian_data,
    k2_level,
    prepare_leaves,
    uniform_cdf,
)
from gpe import CertifiedGPE, GPEExplainer  # noqa: E402
from gpe.explanation import Condition, Rule  # noqa: E402
from gpe.tree_utils import get_leaf_paths  # noqa: E402


@pytest.fixture(scope="module")
def tree_and_data():
    rng = np.random.default_rng(0)
    X, y = gaussian_data(rng, 3000, 1.0)
    return DecisionTreeClassifier(max_depth=6, random_state=0).fit(X, y), X


def test_box_truth_matches_monte_carlo(tree_and_data):
    tree, _ = tree_and_data
    rng = np.random.default_rng(1)
    X_big = rng.standard_normal((2_000_000, WEIGHTS.size))
    pred = tree.predict(X_big)
    truth = BoxTruth(tree, ndtr, WEIGHTS.size)
    checked = 0
    for leaf, path in list(get_leaf_paths(tree).items())[:30]:
        conditions = [c for _, c in path][:3]
        mask = Rule(conditions=conditions).evaluate_batch(X_big)
        if mask.sum() < 20000:
            continue
        for c in tree.classes_:
            sampled = (pred[mask] == c).mean()
            se = np.sqrt(sampled * (1 - sampled) / mask.sum())
            assert truth.precision(conditions, c) == pytest.approx(sampled, abs=5 * se + 1e-4)
        checked += 1
    assert checked >= 5


def test_box_truth_masses_sum_to_one(tree_and_data):
    tree, _ = tree_and_data
    truth = BoxTruth(tree, ndtr, WEIGHTS.size)
    assert truth.mass.sum() == pytest.approx(1.0)
    assert truth.base_rate(0) + truth.base_rate(1) == pytest.approx(1.0)


def test_full_path_has_true_precision_one(tree_and_data):
    tree, _ = tree_and_data
    truth = BoxTruth(tree, ndtr, WEIGHTS.size)
    for leaf, path in get_leaf_paths(tree).items():
        c = tree.classes_[int(np.argmax(tree.tree_.value[leaf][0]))]
        assert truth.precision([cond for _, cond in path], c) == pytest.approx(1.0)


def test_population_truth_is_a_direct_count(tree_and_data):
    tree, X = tree_and_data
    truth = PopulationTruth(tree, X)
    conditions = [Condition(0, "a", ">", 0.0, float32_input=True)]
    mask = X[:, 0] > 0
    assert truth.precision(conditions, 1) == pytest.approx((tree.predict(X[mask]) == 1).mean())
    assert sum(truth.mass_of_leaf.values()) == pytest.approx(1.0)


def test_cached_gpe_gives_the_rules_of_gpe(tree_and_data):
    tree, X = tree_and_data
    rng = np.random.default_rng(2)
    X_cal = rng.standard_normal((800, WEIGHTS.size))
    cached = CachedGPE(tree, X_cal, min_precision=0.95)
    plain = GPEExplainer(tree, min_precision=0.95)
    for leaf, (x, _) in prepare_leaves(tree).items():
        a, b = cached.explain(x, X_cal), plain.explain(x, X_cal)
        assert a.rule.conditions == b.rule.conditions
        assert a.precision == pytest.approx(b.precision, nan_ok=True)


def test_uncorrected_uses_only_the_given_level(tree_and_data):
    tree, X = tree_and_data
    rng = np.random.default_rng(3)
    X_cal = rng.standard_normal((5000, WEIGHTS.size))
    method = UncorrectedGPE(tree, X_cal, min_precision=0.95, delta=0.05, level_of_k=k2_level, search="greedy")
    k = 6
    assert method._level_function(k, 0.05, None, 1)(3) == pytest.approx(0.05 / 21)
    # A weaker correction certifies at least as often as the full family correction
    certified = CertifiedGPE(tree, X_cal, min_precision=0.95, delta=0.05, search="greedy")
    shorter = sum(
        method._explain_leaf(x).complexity <= certified._explain_leaf(x).complexity
        for x, _ in prepare_leaves(tree).values()
    )
    assert shorter == len(prepare_leaves(tree))


def test_adversarial_tree_has_the_designed_truth():
    k, q = 6, 0.9
    tree = adversarial_tree(k, q, 1, seed=0)
    truth = BoxTruth(tree, uniform_cdf, k)
    assert truth.mass.sum() == pytest.approx(1.0)
    # P(at most 1 of 6 literals false) under independent uniforms
    expected = q ** 6 + 6 * (1 - q) * q ** 5
    assert truth.base_rate(1) == pytest.approx(expected, abs=1e-6)
    # Keeping one literal leaves 5 unknown: P(at most 1 of 5 false)
    literal = [Condition(0, "a", ">", 1 - q, float32_input=True)]
    assert truth.precision(literal, 1) == pytest.approx(q ** 5 + 5 * (1 - q) * q ** 4, abs=1e-6)
