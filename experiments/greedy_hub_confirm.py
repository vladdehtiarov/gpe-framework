"""
Confirm a hub table on the real code: a sklearn tree fitted on the whole grid of failure patterns, calibration rows drawn
from the table, UncorrectedGPE(level k(k+1)/2, search='greedy') from experiments/e1_simulation.py (the library class with
only the level replaced). A run is an error when the rule it returns drops a set whose true precision is below tau.

Run: python -m experiments.greedy_hub_confirm --k 12 --a 9 --M0 .. --B .. --r .. --s .. --reps 5000
Output: experiments/results_greedy/hub_confirm.csv (appended)
"""
import argparse
import math
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e1_simulation import DELTA, TAU, UncorrectedGPE, k2_level  # noqa: E402
from greedy_bipartite import hub_table  # noqa: E402
from greedy_counterexample import true_precision  # noqa: E402
from greedy_hub_fast import wilson  # noqa: E402

OUT = Path(__file__).resolve().parent / "results_greedy" / "hub_confirm.csv"


def build(k, a, M0, B, r, s, junk_factor):
    count_probe = hub_table(k, a, 10 ** 12, M0, B, r, s, 1e-6)
    mass, q = count_probe
    nonjunk = mass[:-1].sum() * 10 ** 12
    N = int(math.ceil(nonjunk * junk_factor))
    mass, q = hub_table(k, a, N, M0, B, r, s, 1e-6)
    grid = np.array([[(c >> j) & 1 for j in range(k)] for c in range(1 << k)], dtype=float)
    labels = np.zeros(1 << k, dtype=int)
    for c in range(1 << k):
        if bin(c).count("1") == 1 or q[c] == 0.0:
            labels[c] = 1
    tree = DecisionTreeClassifier(random_state=0).fit(grid, labels)
    return tree, grid, mass, q, N


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--k", type=int, required=True)
    p.add_argument("--a", type=int, required=True)
    p.add_argument("--M0", type=float, required=True)
    p.add_argument("--B", type=float, required=True)
    p.add_argument("--r", type=float, required=True)
    p.add_argument("--s", type=float, required=True)
    p.add_argument("--junk", type=float, default=4.0)
    p.add_argument("--reps", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--method", default="k2_greedy")
    args = p.parse_args()
    warnings.filterwarnings("ignore")
    k = args.k
    tree, grid, mass, q, N = build(k, args.a, args.M0, args.B, args.r, args.s, args.junk)
    truth = true_precision(mass, q, k)
    rng = np.random.default_rng([args.seed, k, N])
    bad = nontrivial = 0
    started = time.time()
    for _ in range(args.reps):
        counts = rng.multinomial(N, mass)
        rows = np.repeat(grid, counts, axis=0)
        if args.method == "certified_greedy":
            from gpe import CertifiedGPE
            explainer = CertifiedGPE(tree, rows, min_precision=TAU, delta=DELTA, search="greedy")
        else:
            explainer = UncorrectedGPE(tree, rows, min_precision=TAU, delta=DELTA, level_of_k=k2_level, search="greedy")
        rule = explainer.explain(np.zeros(k)).rule
        kept = {c.feature_index for c in rule.conditions}
        dropped = sum(1 << j for j in range(k) if j not in kept)
        nontrivial += len(kept) < k
        bad += bool(dropped) and truth[dropped] < TAU - 1e-12
    lo, hi = wilson(bad, args.reps)
    row = dict(k=k, a=args.a, M0=args.M0, B=args.B, r=args.r, s=args.s, N=N, method=args.method, reps=args.reps,
               violations=int(bad), rate=bad / args.reps, ci99_low=lo, ci99_high=hi, nontrivial=nontrivial / args.reps,
               seconds=round(time.time() - started))
    print(row, flush=True)
    old = pd.read_csv(OUT) if OUT.exists() else pd.DataFrame()
    pd.concat([old, pd.DataFrame([row])]).to_csv(OUT, index=False, float_format="%.5f")


if __name__ == "__main__":
    main()
