"""The counterexample rests on these facts about its tree and table."""

import math

import numpy as np
import pytest

from experiments.e1_simulation import TAU
from experiments.k2_counterexample import build_tree, masses, one_run, true_precision
from gpe.tree_utils import get_decision_path


@pytest.mark.parametrize("k", [6, 8])
def test_the_path_of_x_has_all_k_literals(k):
    tree, _ = build_tree(k)
    x = np.zeros(k)
    assert tree.predict(x.reshape(1, -1))[0] == 0
    path = get_decision_path(tree, x)
    assert sorted(c.feature_index for c in path.conditions) == list(range(k))


def test_tree_is_exact_on_the_grid():
    tree, grid = build_tree(8)
    failed = grid.sum(axis=1)
    assert np.array_equal(tree.predict(grid), ((failed == 4) | (failed == 1)).astype(int))


def test_true_precision_formula_against_enumeration():
    k, epsilon = 8, 0.0005
    tree, grid = build_tree(k)
    probabilities, ratio = masses(k, epsilon)
    assert probabilities.sum() == pytest.approx(1.0)
    agree = tree.predict(grid) == 0
    for size in range(1, k + 1):
        kept = set(range(size))
        region = (grid[:, sorted(kept)] == 0).all(axis=1)
        exact = probabilities[region & agree].sum() / probabilities[region].sum()
        assert true_precision(k, kept, ratio) == pytest.approx(exact)
    assert true_precision(k, set(range(k - k // 2)), ratio) == pytest.approx(TAU - epsilon)
    assert true_precision(k, set(range(k - k // 2 + 1)), ratio) == 1.0


def test_every_method_runs_and_reports_only_a_real_shortening():
    k = 6
    tree, grid = build_tree(k)
    probabilities, ratio = masses(k, 0.0005)
    rng = np.random.default_rng(0)
    for method in ("k2_exact", "k2_greedy", "certified_exact"):
        violated, shortened = one_run(tree, grid, k, probabilities, ratio, 3000, rng, method)
        assert not violated or shortened
