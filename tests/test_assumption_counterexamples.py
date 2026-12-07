"""
The assumptions of the guarantee are not decoration: without A1 or A2 the certificate can be wrong
with probability close to 1, whatever N is. Quoted in the thesis as counterexamples.
"""

import numpy as np
import pytest
from sklearn.tree import DecisionTreeClassifier

from gpe import CertifiedGPE
from gpe.explanation import Rule


def agreement(model, literals, c, Z):
    mask = Rule(conditions=list(literals)).evaluate_batch(Z)
    return float((model.predict(Z[mask]) == c).mean())


def test_a1_tree_built_after_seeing_the_calibration_rows():
    """Class 0 is carved around each calibration row, so all of them agree and half of P does not."""
    rng = np.random.default_rng(0)
    n = 500
    X_cal = rng.uniform(0, 1, (n, 2))
    order = np.sort(X_cal[:, 0])
    between = (order[:-1] + order[1:]) / 2
    # Second feature splits the far right off, so that the path to x has a literal to drop
    X_fit = np.vstack([
        np.column_stack([order, np.full(n, 0.5)]),
        np.column_stack([between, np.full(n - 1, 0.5)]),
    ])
    y_fit = np.concatenate([np.zeros(n, dtype=int), np.ones(n - 1, dtype=int)])
    tree = DecisionTreeClassifier(random_state=0).fit(X_fit, y_fit)
    assert (tree.predict(X_cal) == 0).all()

    x = np.array([order[n // 2] + 1e-9, 0.3])
    assert tree.predict(x.reshape(1, -1))[0] == 0
    exp = CertifiedGPE(tree, X_cal, min_precision=0.95, delta=0.05)._explain_leaf(x)
    assert exp.certificate.lower_bound >= 0.95 and exp.complexity < 2

    Z = rng.uniform(0, 1, (400_000, 2))
    assert agreement(tree, exp.rule.conditions, 0, Z) == pytest.approx(0.5, abs=0.05)


def test_a2_population_moves_where_the_calibration_rows_were_not():
    """XOR tree: under P the two features agree, under Q they differ, so every shortened rule flips."""
    rng = np.random.default_rng(1)
    grid = np.array([[0.2, 0.2], [0.2, 0.8], [0.8, 0.2], [0.8, 0.8]])
    tree = DecisionTreeClassifier(random_state=0).fit(grid, [0, 1, 1, 0])

    def sample(n, agree):
        first = rng.random(n) < 0.5
        second = first if agree else ~first
        return np.column_stack([
            np.where(first, rng.uniform(0, 0.5, n), rng.uniform(0.5, 1, n)),
            np.where(second, rng.uniform(0, 0.5, n), rng.uniform(0.5, 1, n)),
        ])

    n = 5000
    X_cal, Q = sample(n, True), sample(n, False)
    x = np.array([0.2, 0.2])
    exp = CertifiedGPE(tree, X_cal, min_precision=0.95, delta=0.05)._explain_leaf(x)
    assert exp.certificate.lower_bound >= 0.95 and exp.complexity == 1
    assert agreement(tree, exp.rule.conditions, 0, X_cal) == 1.0
    assert agreement(tree, exp.rule.conditions, 0, Q) == 0.0
