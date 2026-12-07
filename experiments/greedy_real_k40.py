"""
The k = 40 table of the greedy counterexample on the real code.

greedy_lazy estimates the error rate of the greedy rule on Poisson cell counts and draws only the cells along the
path of the search. This script closes the two gaps between that model and the package.

  build   The distribution and the tree. The table of lazy_search_k40_seed4.json is a distribution P over cells
          (a cell is the set of failed path literals plus a column u that separates agreeing rows from the others);
          a sklearn tree is fitted on its patterns as in greedy_lazy_confirm. Checked: the tree predicts every
          pattern as labelled, the path of x holds exactly the 40 literals, every subset inside A has precision 1
          and every subset with a B literal has precision below tau.
  real    Calibration rows are drawn from P (a Poisson count per cell), handed to the package (CertifiedGPE with
          the level delta / (k(k+1)/2), search='greedy'), and the same counts are replayed through
          greedy_lazy.choose. Both must drop the same literals.
  replay  The same replay on full tables without the package, many repetitions: the error rate of the decision
          rule on all cells, with no lazy drawing.

Run: python experiments/greedy_real_k40.py build --tree /path/tree.pkl
     python experiments/greedy_real_k40.py real --tree /path/tree.pkl --first 0 --reps 100 --out part.csv
     python experiments/greedy_real_k40.py replay --first 0 --reps 5000 --out part.csv
"""

import argparse
import json
import pickle
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e1_simulation import DELTA, TAU, UncorrectedGPE  # noqa: E402
from greedy_lazy import KminTable, choose, free_cg  # noqa: E402

HERE = Path(__file__).resolve().parent
POINT = json.loads((HERE / "results_greedy" / "lazy_search_k40_seed4.json").read_text())
K = POINT["k"]
A = POINT["params"]["a"]
NB = K - A
ALPHA = DELTA / (K * (K + 1) / 2)
EPS = 1e-6


def table():
    """Mean counts per cell. A cell is a mask over the A literals, alone or with one B literal."""
    p = POINT["params"]
    c, g = free_cg(A, p["M0"], p["B"], p["r"], p["s"], p["cm"], p["cg"])
    c, g = np.asarray(c), np.asarray(g)
    kappa = (1 - (TAU - EPS)) / (TAU - EPS)
    masks = np.arange(1 << A)
    bits = ((masks[:, None] >> np.arange(A)) & 1).astype(np.float32)
    size = bits.sum(axis=1).astype(int)
    mean_a = c[size]  # A-cell: rows agree
    mean_g = g[size]  # B-cell: agreeing rows, the same for every b
    mean_w = kappa * (c[size] + g[size])  # B-cell: the other rows
    return bits, size, mean_a, mean_g, mean_w


def x_point():
    x = np.zeros(K + 1, dtype=np.float32)
    x[K] = 0.75
    return x


def zeta(values):
    """Sum over submasks along the last axis: out[..., P] = sum of values[..., Q] over Q inside P."""
    out = np.array(values, dtype=np.int64)
    shape = out.shape
    for i in range(A):
        view = out.reshape(shape[:-1] + (-1, 2, 1 << i))
        view[..., 1, :] += view[..., 0, :]
    return out


def build(tree_path):
    bits, size, mean_a, mean_g, mean_w = table()
    n_cells = 1 << A

    def block(columns, u, b=None):
        rows = np.zeros((len(columns), K + 1), dtype=np.float32)
        rows[:, :A] = columns
        if b is not None:
            rows[:, b] = 1
        rows[:, K] = u
        return rows

    # x twice, every singleton twice: as in greedy_lazy_confirm.build
    head = [x_point(), x_point()]
    head[1][K] = 0.25
    labels = [0, 0]
    for j in range(K):
        for u in (0.25, 0.75):
            e = np.zeros(K + 1, dtype=np.float32)
            e[j] = 1
            e[K] = u
            head.append(e)
            labels.append(1)
    parts, part_labels = [np.array(head)], [np.array(labels)]
    inner = (size >= 2) & (mean_a > 0)
    parts.append(block(bits[inner], 0.75))
    part_labels.append(np.zeros(inner.sum(), dtype=int))
    with_b = (size >= 1) & (mean_w > 0)  # size 0 is the B singleton, already labelled
    for b in range(A, K):
        parts.append(block(bits[with_b], 0.25, b))
        part_labels.append(np.ones(with_b.sum(), dtype=int))
        parts.append(block(bits[with_b], 0.75, b))
        part_labels.append(np.zeros(with_b.sum(), dtype=int))
    train = np.vstack(parts)
    label = np.concatenate(part_labels)
    weight = np.ones(len(train))
    weight[: 2 + 2 * K] = 1e6
    start = time.time()
    tree = DecisionTreeClassifier(random_state=0).fit(train, label, sample_weight=weight)
    fit_seconds = time.time() - start
    assert (tree.predict(train) == label).all()
    path = tree.decision_path(x_point()[None, :]).indices
    features = [int(tree.tree_.feature[n]) for n in path if tree.tree_.feature[n] >= 0]
    assert sorted(features) == list(range(K)), features

    # True precision of every subset under P, from the cell means: P inside A, alone and with one B literal
    inside = zeta_float(mean_a)
    good = zeta_float(mean_g)
    bad = zeta_float(mean_w)
    with_one_b = (inside + good) / (inside + good + bad)
    assert np.allclose(with_one_b, TAU - EPS, rtol=0, atol=1e-12) and with_one_b.max() < TAU
    report = dict(
        k=K, a=A, alpha=ALPHA, cells=int((mean_a > 0).sum() + NB * ((mean_g + mean_w) > 0).sum()),
        train_rows=len(train), nodes=int(tree.tree_.node_count), leaves=int(tree.get_n_leaves()),
        depth=int(tree.get_depth()), path_literals=len(features), fit_seconds=round(fit_seconds, 1),
        expected_rows=float(mean_a.sum() + NB * (mean_g.sum() + mean_w.sum())),
        precision_with_b_max=float(with_one_b.max()), precision_with_b_min=float(with_one_b.min()),
        n_cells_a=n_cells,
    )
    with open(tree_path, "wb") as handle:
        pickle.dump(tree, handle)
    (HERE / "results_greedy" / "real_k40_build.json").write_text(json.dumps(report, indent=1))
    print(report, flush=True)


def zeta_float(values):
    out = np.array(values, dtype=np.float64)
    for i in range(A):
        view = out.reshape(-1, 2, 1 << i)
        view[:, 1, :] += view[:, 0, :]
    return out


def draw(rng, mean_a, mean_g, mean_w):
    count_a = rng.poisson(mean_a)
    count_g = rng.poisson(np.broadcast_to(mean_g, (NB, len(mean_g))))
    count_w = rng.poisson(np.broadcast_to(mean_w, (NB, len(mean_w))))
    return count_a, count_g, count_w


def replay(count_a, count_g, count_w, a_cols, b_cols, kmin):
    """greedy_lazy.choose on the full counts. Returns (A literals dropped, picked a B literal, step of the pick)."""
    sum_a, sum_g, sum_w = zeta(count_a), zeta(count_g), zeta(count_w)
    P = 0
    free = np.ones((1, A), dtype=bool)
    alive = np.ones(1, dtype=bool)
    a_cols = np.asarray(a_cols)
    b_cols = np.asarray(b_cols)
    for step in range(A + 1):
        nP = np.array([sum_a[P]])
        X = (sum_a[P | (1 << a_cols)] - sum_a[P])[None, :]
        G = sum_g[b_cols, P][None, :]
        W = sum_w[b_cols, P][None, :]
        moveA, moveB, bestA = choose(nP, X, G, W, free, alive, kmin)
        if moveB[0]:
            return {j for j in range(A) if P >> j & 1}, True, step
        if not moveA[0]:
            break
        P |= 1 << int(a_cols[int(bestA[0])])
        free[0, int(bestA[0])] = False
    return {j for j in range(A) if P >> j & 1}, False, -1


def rows_from_counts(rng, bits, count_a, count_g, count_w):
    masks = np.arange(len(bits))
    total = int(count_a.sum() + count_g.sum() + count_w.sum())
    rows = np.zeros((total, K + 1), dtype=np.float32)
    at = 0

    def put(counts, low, high, b=None):
        nonlocal at
        n = int(counts.sum())
        if n:
            rows[at:at + n, :A] = bits[np.repeat(masks, counts)]
            if b is not None:
                rows[at:at + n, b] = 1
            rows[at:at + n, K] = rng.uniform(low, high, n)
        at += n

    put(count_a, 0.5, 1.0)
    for i in range(NB):
        put(count_g[i], 0.5, 1.0, A + i)
        put(count_w[i], 0.0, 0.5, A + i)
    return rows


def run_real(tree_path, first, reps, out):
    from gpe.certified import _path_nodes
    warnings.filterwarnings("ignore")
    with open(tree_path, "rb") as handle:
        tree = pickle.load(handle)
    bits, size, mean_a, mean_g, mean_w = table()
    order = [int(tree.tree_.feature[n]) for n in _path_nodes(tree, x_point())[:-1]]
    rank = {f: i for i, f in enumerate(order)}
    a_cols = sorted(range(A), key=rank.get)
    b_cols = sorted(range(NB), key=lambda b: rank[A + b])
    kmin = KminTable(ALPHA)
    done = []
    for rep in range(first, first + reps):
        start = time.time()
        rng = np.random.default_rng([K, A, 1, rep])
        count_a, count_g, count_w = draw(rng, mean_a, mean_g, mean_w)
        rows = rows_from_counts(rng, bits, count_a, count_g, count_w)
        explainer = UncorrectedGPE(tree, rows, min_precision=TAU, delta=DELTA,
                                   level_of_k=lambda kk, budget: ALPHA, search="greedy")
        explanation = explainer.explain(x_point())
        kept = {cond.feature_index for cond in explanation.rule.conditions}
        dropped = set(range(K)) - kept
        real_err = any(j >= A for j in dropped)
        lazy_a, lazy_err, step = replay(count_a, count_g, count_w, a_cols, b_cols, kmin)
        if lazy_err:
            same = real_err and lazy_a <= dropped
        else:
            same = (not real_err) and dropped == lazy_a
        cert = explanation.certificate
        done.append(dict(
            rep=rep, rows=len(rows), dropped=len(dropped), real_error=int(real_err), replay_error=int(lazy_err),
            replay_step=step, same=int(same), K=cert.K, n=cert.n, lower_bound=cert.lower_bound,
            search=cert.search, seconds=round(time.time() - start, 1),
        ))
        print(done[-1], flush=True)
        pd.DataFrame(done).to_csv(out, index=False)
        del rows, explainer, explanation


def run_replay(first, reps, out):
    bits, size, mean_a, mean_g, mean_w = table()
    kmin = KminTable(ALPHA)
    a_cols, b_cols = list(range(A)), list(range(NB))
    done = []
    for rep in range(first, first + reps):
        rng = np.random.default_rng([K, A, 2, rep])
        _, err, step = replay(*draw(rng, mean_a, mean_g, mean_w), a_cols, b_cols, kmin)
        done.append((rep, int(err), step))
        if len(done) % 500 == 0:
            pd.DataFrame(done, columns=["rep", "error", "step"]).to_csv(out, index=False)
    pd.DataFrame(done, columns=["rep", "error", "step"]).to_csv(out, index=False)
    print(first, reps, sum(e for _, e, _ in done), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["build", "real", "replay"])
    parser.add_argument("--tree")
    parser.add_argument("--first", type=int, default=0)
    parser.add_argument("--reps", type=int, default=1)
    parser.add_argument("--out")
    args = parser.parse_args()
    if args.mode == "build":
        build(args.tree)
    elif args.mode == "real":
        run_real(args.tree, args.first, args.reps, args.out)
    else:
        run_replay(args.first, args.reps, args.out)
