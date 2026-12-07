"""
A structured attack on greedy search at the level delta / (k(k+1)/2), next to the random search in
greedy_counterexample.py. At every step the good child has precision g, and every other child sits just under tau.

Run: python experiments/greedy_staircase.py
Output: experiments/results_greedy/staircase.csv; the best setting is rerun on fresh replicates.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from greedy_counterexample import TAU, error_rate, greedy_run, k2_alpha, min_agreeing  # noqa: E402

OUT = Path(__file__).resolve().parent / "results_greedy" / "staircase.csv"


def staircase(k, epsilon, good):
    size = 1 << k
    agree, other = np.zeros(size), np.zeros(size)
    agree[0] = 1.0

    def seen(mask, values):
        return sum(values[cell] for cell in range(size) if cell & ~mask == 0 and values[cell] > 0)

    prefix = 0
    for step in range(k - 1):
        for j in range(step + 1, k):
            mask = prefix | (1 << j)
            target = seen(mask, agree) * (1 - (TAU - epsilon)) / (TAU - epsilon)
            other[mask] += max(0.0, target - seen(mask, other))
        mask = prefix | (1 << step)
        disagree = seen(mask, other)
        if disagree > 0:
            agree[mask] += max(0.0, disagree * good / (1 - good) - seen(mask, agree))
        prefix = mask
    mass = agree + other
    q = np.divide(agree, mass, out=np.ones(size), where=mass > 0)
    return mass / mass.sum(), q


def main():
    rng = np.random.default_rng(1)
    rows = []
    for k in (6, 8, 10):
        for N in (2000, 20000, 100000):
            table = min_agreeing(N, k2_alpha(k))
            for good in (0.96, 0.965, 0.97, 0.98, 0.99):
                for epsilon in (0.0005, 0.002, 0.005):
                    mass, q = staircase(k, epsilon, good)
                    rate, nontrivial = error_rate(mass, q, k, N, table, rng, 8000, greedy_run)
                    rows.append(dict(k=k, N=N, good=good, epsilon=epsilon, rate=rate, nontrivial=nontrivial, replicates=8000))
    frame = pd.DataFrame(rows).sort_values("rate", ascending=False)
    best = frame.iloc[0]
    k, N = int(best["k"]), int(best["N"])
    mass, q = staircase(k, best["epsilon"], best["good"])
    fresh, _ = error_rate(mass, q, k, N, min_agreeing(N, k2_alpha(k)), np.random.default_rng(99), 100000, greedy_run)
    frame["best_rerun_on_100000"] = [fresh] + [np.nan] * (len(frame) - 1)
    frame.to_csv(OUT, index=False, float_format="%.5f")
    print(frame.head(4).to_string(index=False))


if __name__ == "__main__":
    main()
