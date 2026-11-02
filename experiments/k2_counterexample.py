"""
Exhaustive search at the level delta / (k(k+1)/2) does not hold delta: a hand-built table, a real tree, the real code.

Literals are binary features, x is all zeros. P puts mass m0 on x's cell, where the tree agrees, and mass m on each
cell with exactly k//2 failed literals, where it does not. A rule keeping k - k//2 literals then sees x's cell and one
disagreeing cell of its own. The rule's precision is just under tau, and the C(k, k//2) disagreeing counts are nearly
independent, so the chance that one of these rules passes grows like C(k, k//2) * alpha, not k(k+1)/2 * alpha.

Run: python -m experiments.k2_counterexample
Output: experiments/results_greedy/k2_counterexample.csv
"""

import argparse
import math
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

from experiments.e1_simulation import DELTA, TAU, UncorrectedGPE, k2_level
from gpe import CertifiedGPE

OUT = Path(__file__).resolve().parent / "results_greedy" / "k2_counterexample.csv"


def build_tree(k):
    """f = 1 on cells with k//2 failed literals. Single failed literals have no mass and keep the path k long."""
    grid = np.array([[(cell >> j) & 1 for j in range(k)] for cell in range(1 << k)], dtype=float)
    failed = grid.sum(axis=1)
    return DecisionTreeClassifier(random_state=0).fit(grid, ((failed == k // 2) | (failed == 1)).astype(int)), grid


def masses(k, epsilon):
    """Probabilities of the cells, and m / m0, so that a rule that keeps k - k//2 literals has precision tau - epsilon."""
    s = k // 2
    precision = TAU - epsilon
    ratio = (1 - precision) / precision
    m0 = 1 / (1 + math.comb(k, s) * ratio)
    probabilities = np.zeros(1 << k)
    probabilities[0] = m0
    for cell in range(1 << k):
        if bin(cell).count("1") == s:
            probabilities[cell] = m0 * ratio
    return probabilities, ratio


def true_precision(k, kept, ratio):
    """p(S) of a rule keeping these literals: C(dropped, k//2) disagreeing cells next to x's cell."""
    return 1 / (1 + math.comb(k - len(kept), k // 2) * ratio)


def one_run(tree, grid, k, probabilities, ratio, N, rng, method):
    rows = grid[rng.choice(1 << k, N, p=probabilities)]
    if method == "certified_exact":
        explainer = CertifiedGPE(tree, rows, min_precision=TAU, delta=DELTA, search="exact")
    else:
        search = "exact" if method == "k2_exact" else "greedy"
        explainer = UncorrectedGPE(tree, rows, min_precision=TAU, delta=DELTA, level_of_k=k2_level, search=search)
    rule = explainer.explain(np.zeros(k)).rule
    kept = {c.feature_index for c in rule.conditions}
    return true_precision(k, kept, ratio) < TAU, len(kept) < k


def wilson(hits, n, z=2.5758):
    p = hits / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reps", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    warnings.filterwarnings("ignore")
    rows = []
    for k, N, epsilon in ((8, 20000, 0.0005), (10, 2000, 0.0005), (10, 20000, 0.0005), (12, 20000, 0.0005)):
        tree, grid = build_tree(k)
        probabilities, ratio = masses(k, epsilon)
        for method in ("k2_exact", "k2_greedy", "certified_exact"):
            rng = np.random.default_rng([args.seed, k, N])
            started = time.time()
            outcome = np.array([one_run(tree, grid, k, probabilities, ratio, N, rng, method) for _ in range(args.reps)])
            hits = int(outcome[:, 0].sum())
            low, high = wilson(hits, args.reps)
            rows.append(dict(k=k, N=N, epsilon=epsilon, method=method, reps=args.reps, alpha_k2=DELTA / (k * (k + 1) / 2),
                             violations=hits, rate=hits / args.reps, ci99_low=low, ci99_high=high,
                             nontrivial=float(outcome[:, 1].mean()), seconds=round(time.time() - started)))
            print(rows[-1], flush=True)
            OUT.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(rows).to_csv(OUT, index=False, float_format="%.5f")


if __name__ == "__main__":
    main()
