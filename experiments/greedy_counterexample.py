"""
Can a greedy search that corrects only for its own k(k+1)/2 tests be pushed above delta?

No proof covers this level: the tests are chosen by the data, so a union bound over
them does not apply. If a distribution breaks it, the dissertation must say so; if a
serious search finds none, that is evidence and not a proof, and the text says that too.

The rows of the population fall into cells: a cell is the set F of literals of the
path that fail, and a share q_F of its rows agree with the model. Any tree path can
realise such a table, because splits off the path can set q_F. The whole table is
then one point of the search.

    python experiments/greedy_counterexample.py --minutes 30
Output: experiments/results_greedy/
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.stats import binom

OUT_DIR = Path(__file__).resolve().parent / "results_greedy"
TAU = 0.95
DELTA = 0.05


def k2_alpha(k, delta=DELTA):
    return delta / (k * (k + 1) / 2)


def full_alpha(k, delta=DELTA):
    return delta / (2 ** k - 2)


def min_agreeing(N, alpha, tau=TAU):
    """K_min[n]: the least K with Clopper-Pearson lower limit at level alpha >= tau; n+1 if none."""
    table = np.zeros(N + 1, dtype=np.int64)
    table[0] = 1
    K = 0
    for n in range(1, N + 1):
        # L_alpha(K, n) >= tau is the same as P(Bin(n, tau) >= K) <= alpha
        K = max(K, 1)
        while K <= n and binom.sf(K - 1, n, tau) > alpha:
            K += 1
        table[n] = K
    return table


def subset_sum(values, k):
    """For every mask T, the sum of values over all F that are subsets of T (last axis)."""
    out = values.copy()
    for bit in range(k):
        step = 1 << bit
        for start in range(step, 1 << k, step * 2):
            out[..., start:start + step] += out[..., start - step:start]
    return out


def true_precision(mass, q, k):
    """p(T) for dropped literals T: rows of cells F inside T, agreement weighted."""
    n = subset_sum(mass, k)
    K = subset_sum(mass * q, k)
    return np.divide(K, n, out=np.ones_like(K), where=n > 0)


def greedy_run(n, K, k, table):
    """
    The loop of CertifiedGPE._search_greedy for many calibration sets at once.

    n, K: (replicates, 2^k). Returns the mask of dropped literals, 0 when nothing certified.
    """
    replicates = n.shape[0]
    index = np.arange(replicates)
    passed = K >= table[n]
    current = np.zeros(replicates, dtype=np.int64)
    for _ in range(k - 1):
        candidates = current[:, None] | (1 << np.arange(k))
        usable = (candidates != current[:, None]) & passed[index[:, None], candidates] & (n[index[:, None], candidates] > 0)
        if not usable.any():
            break
        n_c = n[index[:, None], candidates].astype(float)
        K_c = K[index[:, None], candidates].astype(float)
        # Largest coverage, then highest ratio, then the lowest literal position (as in the code)
        score = n_c + (K_c / np.maximum(n_c, 1)) * 0.5
        score[~usable] = -1
        best = np.argmax(score, axis=1)
        moves = usable.any(axis=1)
        current[moves] = candidates[index[moves], best[moves]]
    return current


def shortest_run(n, K, k, table):
    """Exhaustive search for the shortest rule at the same level, largest coverage on ties."""
    popcount = np.array([bin(mask).count("1") for mask in range(1 << k)])
    passed = (K >= table[n]) & (n > 0)
    passed[:, (popcount == 0) | (popcount == k)] = False
    # Most dropped literals first, then the largest coverage
    score = np.where(passed, popcount * (n.max() + 2.0) + n, -1.0)
    best = np.argmax(score, axis=1)
    best[score.max(axis=1) < 0] = 0
    return best


def error_rate(mass, q, k, N, table, rng, replicates, search=greedy_run):
    cells = np.concatenate([mass * q, mass * (1 - q)])
    cells = np.clip(cells, 0, None)
    counts = rng.multinomial(N, cells / cells.sum(), size=replicates)
    size = 1 << k
    agree, other = counts[:, :size], counts[:, size:]
    K = subset_sum(agree, k)
    n = K + subset_sum(other, k)
    chosen = search(n, K, k, table)
    truth = true_precision(mass, q, k)
    bad = (chosen != 0) & (truth[chosen] < TAU - 1e-12)
    return float(bad.mean()), float((chosen != 0).mean())


def symmetric_table(k, masses, qs):
    """Cell values that depend only on how many literals fail."""
    popcount = np.array([bin(mask).count("1") for mask in range(1 << k)])
    return np.array(masses)[popcount], np.array(qs)[popcount]


def random_start(k, rng):
    kind = rng.integers(0, 4)
    size = 1 << k
    popcount = np.array([bin(mask).count("1") for mask in range(size)])
    if kind == 0:  # Free table
        mass = rng.dirichlet(np.full(size, 0.3))
        q = rng.uniform(0.85, 1.0, size)
    elif kind == 1:  # Symmetric by level, with the action on one level
        level = rng.integers(1, k)
        masses = rng.dirichlet(np.full(k + 1, 0.5))
        qs = np.ones(k + 1)
        qs[level:] = rng.uniform(0.8, 0.97)
        mass, q = symmetric_table(k, masses, qs)
        mass = mass / mass.sum()
    elif kind == 2:  # Everything close to tau, so that many subsets sit at the boundary
        mass = rng.dirichlet(np.full(size, 2.0))
        q = np.clip(TAU + rng.normal(0, 0.01, size), 0, 1)
    else:  # Pure lower levels, boundary cells above them
        level = rng.integers(1, k)
        mass = rng.dirichlet(np.full(size, 1.0))
        q = np.where(popcount < level, 1.0, np.clip(TAU + rng.normal(-0.005, 0.01, size), 0, 1))
    return mass, q


def search(k, N, alpha, seconds, seed, search_kind, replicates=4000):
    """Population search with restarts: mutate the best tables, keep what raises the error rate."""
    rng = np.random.default_rng(seed)
    table = min_agreeing(N, alpha)
    run = greedy_run if search_kind == "greedy" else shortest_run
    started = time.time()
    best = dict(rate=-1.0)
    history = []
    population = []
    while time.time() - started < seconds:
        if len(population) < 8 or rng.random() < 0.15:
            mass, q = random_start(k, rng)
        else:
            parent = population[rng.integers(0, len(population))]
            scale = 10 ** rng.uniform(-3, -1)
            mass = parent["mass"] * np.exp(rng.normal(0, scale * 10, parent["mass"].shape))
            mass = mass / mass.sum()
            q = np.clip(parent["q"] + rng.normal(0, scale, parent["q"].shape), 0, 1)
        rate, certified = error_rate(mass, q, k, N, table, rng, replicates, run)
        item = dict(rate=rate, certified=certified, mass=mass, q=q)
        population.append(item)
        population = sorted(population, key=lambda v: -v["rate"])[:16]
        if rate > best["rate"]:
            best = item
            history.append((time.time() - started, rate))
    # The search picks the luckiest evaluation, so the reported rate comes from fresh replicates
    fresh = np.random.default_rng(seed + 1000)
    confirmed = []
    for item in population[:5]:
        rate, certified = error_rate(item["mass"], item["q"], k, N, table, fresh, 100000, run)
        confirmed.append(dict(item, rate=rate, certified=certified))
    return max(confirmed, key=lambda v: v["rate"]), history


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--minutes", type=float, default=30)
    parser.add_argument("--k", nargs="*", type=int, default=[4, 6, 8])
    parser.add_argument("--N", nargs="*", type=int, default=[2000, 20000])
    args = parser.parse_args()
    OUT_DIR.mkdir(exist_ok=True)
    settings = [
        (k, N, name, level(k), kind)
        for k in args.k
        for N in args.N
        for name, level, kind in (("k2", k2_alpha, "greedy"), ("k2", k2_alpha, "shortest"), ("full", full_alpha, "greedy"))
    ]
    seconds = args.minutes * 60 / len(settings)
    rows = []
    for k, N, name, alpha, kind in settings:
        best, history = search(k, N, alpha, seconds, seed=k * 100 + N % 97, search_kind=kind)
        row = dict(k=k, N=N, level=name, alpha=alpha, search=kind, seconds=seconds,
                   best_error_rate=best["rate"], se=(best["rate"] * (1 - best["rate"]) / 100000) ** 0.5,
                   certified=best["certified"], above_delta=best["rate"] > DELTA)
        rows.append(row)
        np.savez_compressed(OUT_DIR / f"best_{name}_{kind}_k{k}_N{N}.npz", mass=best["mass"], q=best["q"])
        print(json.dumps(row), flush=True)
    (OUT_DIR / "search.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
