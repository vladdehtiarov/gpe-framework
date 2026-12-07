"""
Differential check of greedy_lazy against the real code, on the same calibration rows.

greedy_lazy draws only the cells along greedy's path; that the fresh cells are independent is an argument about
Poisson counts, and what can be checked is the decision rule. Here every cell of a small free-family table gets a
Poisson count, the rows are handed to the real code, and the same counts are replayed through greedy_lazy.choose.
Both must drop the same literals: the same set when neither errs, and when the replay picks a B literal, the real
rule must drop a B literal as well, on top of the A literals the replay had dropped by then.
Poisson counts with no fixed N: the guarantee holds given N, so it holds in the mixture too.

The model is a sklearn tree. Features 0..k-1 are the path literals (value 1 = the literal fails), feature k is an
extra column u. Training patterns: x (all zeros), every singleton (opposite class, so x's leaf is x alone and its
path holds all k literals), every A-cell with mass (x's class), and every B-cell twice, with u = 0.25 (opposite
class) and u = 0.75 (x's class). The tree is grown until it is pure, so it predicts every pattern as labelled; the
test checks that, and that x's path has exactly k literals.

Calibration rows: Poisson counts per cell; A-cell rows agree; B-cell rows hold g agreeing rows (u in [0.5, 1))
and w others (u in [0, 0.5)).

The explainer is UncorrectedGPE from e1_simulation (CertifiedGPE with the level replaced by delta / (k(k+1)/2)),
search='greedy', at the level delta / (k(k+1)/2) or at a larger level given by --alpha, which makes bad sets
pass often, so both branches are exercised.

Run: python experiments/greedy_lazy_confirm.py
Output: experiments/results_greedy/lazy_confirm.csv
"""

import argparse
import itertools
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e1_simulation import DELTA, TAU, UncorrectedGPE, k2_level  # noqa: E402
from greedy_lazy import KminTable, choose, free_cg  # noqa: E402

OUT = Path(__file__).resolve().parent / "results_greedy" / "lazy_confirm.csv"
EPS = 1e-6


def x_point(k):
    x = np.zeros(k + 1)
    x[k] = 0.75
    return x


def build(k, a, c, g):
    kappa = (1 - (TAU - EPS)) / (TAU - EPS)
    patterns, agree_mean, other_mean = [], [], []
    for size in range(a + 1):
        for Q in itertools.combinations(range(a), size):
            row = np.zeros(k + 1)
            row[list(Q)] = 1
            if c[size] > 0:
                patterns.append(row)
                agree_mean.append(c[size])
                other_mean.append(0.0)
            for b in range(a, k):
                w = kappa * (c[size] + g[size])
                if g[size] + w > 0:
                    rb = row.copy()
                    rb[b] = 1
                    patterns.append(rb)
                    agree_mean.append(g[size])
                    other_mean.append(w)
    patterns = np.array(patterns)
    agree_mean, other_mean = np.array(agree_mean), np.array(other_mean)

    # Training set; u is 0.75 where rows agree and 0.25 where they do not, as in the calibration rows
    x_low = x_point(k)
    x_low[k] = 0.25
    train, label = [x_point(k), x_low], [0, 0]  # x's cell has no disagreeing rows, so u does not matter there
    for j in range(k):
        for u in (0.25, 0.75):  # both values, or a split on u alone would isolate x
            e = np.zeros(k + 1)
            e[j] = 1
            e[k] = u
            train.append(e)
            label.append(1)
    for p, ag, ot in zip(patterns, agree_mean, other_mean):
        if p[:k].sum() == 1:
            continue  # a singleton: already labelled; a B singleton holds only disagreeing rows (g[0] = 0)
        if ot == 0:
            q = p.copy()
            q[k] = 0.75
            train.append(q)
            label.append(0)
        else:
            for u, lab in ((0.25, 1), (0.75, 0)):
                q = p.copy()
                q[k] = u
                train.append(q)
                label.append(lab)
    # Heavy x and singletons: while any singleton is left beside x, a path literal is the best split, so u never
    # enters x's path
    weight = np.ones(len(train))
    weight[: 2 + 2 * k] = 1e6
    tree = DecisionTreeClassifier(random_state=0).fit(np.array(train), np.array(label), sample_weight=weight)
    assert (tree.predict(np.array(train)) == np.array(label)).all()
    path = tree.decision_path(x_point(k)[None, :]).indices
    features = {int(tree.tree_.feature[n]) for n in path if tree.tree_.feature[n] >= 0}
    assert features == set(range(k)), features

    return tree, patterns, agree_mean, other_mean


def path_rank(tree, k):
    """Position of each literal on x's path: CertifiedGPE breaks the last tie by it, greedy_lazy by index."""
    from gpe.certified import _path_nodes
    order = [int(tree.tree_.feature[n]) for n in _path_nodes(tree, x_point(k))[:-1]]
    return {f: i for i, f in enumerate(order)}


def replay(k, a, patterns, ag, ot, alpha, rank):
    """
    greedy_lazy.choose on full cell counts, with columns sorted by path position so that ties break as in the
    real code. Returns (A literals dropped, picked a B literal).
    """
    kmin = KminTable(alpha)
    nb = k - a
    A_count = {}
    B_agree = np.zeros((nb, 1 << a), dtype=np.int64)
    B_other = np.zeros((nb, 1 << a), dtype=np.int64)
    for p, x_ag, x_ot in zip(patterns, ag, ot):
        mask = sum(1 << j for j in range(a) if p[j])
        bs = [b for b in range(a, k) if p[b]]
        if not bs:
            A_count[mask] = A_count.get(mask, 0) + int(x_ag)
        else:
            B_agree[bs[0] - a, mask] += x_ag
            B_other[bs[0] - a, mask] += x_ot

    def subsets(P):
        Q = P
        while True:
            yield Q
            if Q == 0:
                return
            Q = (Q - 1) & P

    a_cols = sorted(range(a), key=rank.get)
    b_cols = sorted(range(nb), key=lambda b: rank[a + b])
    P = 0
    free = np.ones((1, a), dtype=bool)
    alive = np.ones(1, dtype=bool)
    for _ in range(a + 1):
        subs = list(subsets(P))
        nP = np.array([sum(A_count.get(Q, 0) for Q in subs)])
        X = np.array([[sum(A_count.get(Q | (1 << j), 0) for Q in subs) for j in a_cols]])
        G = np.array([[B_agree[b, subs].sum() for b in b_cols]])
        W = np.array([[B_other[b, subs].sum() for b in b_cols]])
        moveA, moveB, bestA = choose(nP, X, G, W, free, alive, kmin)
        if moveB[0]:
            return {j for j in range(a) if P >> j & 1}, True
        if not moveA[0]:
            break
        j = a_cols[int(bestA[0])]
        P |= 1 << j
        free[0, int(bestA[0])] = False
    return {j for j in range(a) if P >> j & 1}, False


def main():
    warnings.filterwarnings("ignore")
    rows_out = []
    cases = [  # small tables, so the real code runs fast; the larger levels make B literals pass
        dict(k=9, a=5, M0=300, B=150, r=1.0, s=1.5, cm=0.0, cg=0.0),
        dict(k=10, a=6, M0=200, B=80, r=0.8, s=2.0, cm=0.2, cg=-0.2),
        dict(k=8, a=4, M0=500, B=300, r=1.2, s=1.0, cm=0.0, cg=0.3),
    ]
    for case in cases:
        k, a = case["k"], case["a"]
        c, g = free_cg(a, case["M0"], case["B"], case["r"], case["s"], case["cm"], case["cg"])
        tree, patterns, agree_mean, other_mean = build(k, a, c, g)
        rank = path_rank(tree, k)
        for alpha in (DELTA / (k * (k + 1) / 2), 0.05, 0.2):
            rng = np.random.default_rng([k, a, int(alpha * 1e6)])
            same = errors = 0
            reps = 150
            for _ in range(reps):
                ag = rng.poisson(agree_mean)
                ot = rng.poisson(other_mean)
                rows_a = np.repeat(patterns, ag, axis=0)
                rows_a[:, k] = rng.uniform(0.5, 1.0, len(rows_a))
                rows_o = np.repeat(patterns, ot, axis=0)
                rows_o[:, k] = rng.uniform(0.0, 0.5, len(rows_o))
                rows = np.vstack([rows_a, rows_o])
                explainer = UncorrectedGPE(tree, rows, min_precision=TAU, delta=DELTA,
                                           level_of_k=lambda kk, budget, al=alpha: al, search="greedy")
                kept = {cond.feature_index for cond in explainer.explain(x_point(k)).rule.conditions}
                dropped = set(range(k)) - kept
                lazy_A, lazy_err = replay(k, a, patterns, ag, ot, alpha, rank)
                real_err = any(j >= a for j in dropped)
                if lazy_err:
                    ok = real_err and lazy_A <= dropped
                else:
                    ok = (not real_err) and dropped == lazy_A
                same += ok
                errors += lazy_err
            row = dict(case, alpha=alpha, reps=reps, agree=same, lazy_errors=errors)
            print(row, flush=True)
            rows_out.append(row)
    OUT.parent.mkdir(exist_ok=True)
    pd.DataFrame(rows_out).to_csv(OUT, index=False, float_format="%.6g")


if __name__ == "__main__":
    main()
