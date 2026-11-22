"""
k = 4 is the first open case (k = 3: k(k+1)/2 = 6 = 2^3 - 2, covered by the union bound). The cell table has 16 cells;
the junk cell F = {all} never lies in a tested region. Parameters: expected agreeing and disagreeing counts of the 15
other cells (Poisson, N large), optimised by hill climbing on the exact greedy loop with a fixed random seed.

Run: python experiments/greedy_k4_opt.py K SECONDS SEED SCALE
Output: experiments/results_greedy/k4_opt_*.json (fresh-replicate rate with 99% Wilson interval)
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from greedy_hub_fast import kmin_table  # noqa: E402
from greedy_counterexample import TAU, greedy_run, k2_alpha, subset_sum, true_precision  # noqa: E402

OUT = Path(__file__).resolve().parent / "results_greedy"


def wilson(hits, n, z=2.5758):
    p = hits / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def rate(agree, dis, k, alpha, reps, seed):
    rng = np.random.default_rng(seed)
    size = 1 << k
    a = rng.poisson(agree, size=(reps, size))
    d = rng.poisson(dis, size=(reps, size))
    K = subset_sum(a, k)
    n = K + subset_sum(d, k)
    table = kmin_table(int(n.max()) + 1, alpha)
    chosen = greedy_run(n, K, k, table)
    mass = agree + dis
    q = np.divide(agree, mass, out=np.ones(size), where=mass > 0)
    truth = true_precision(mass, q, k)
    bad = (chosen != 0) & (truth[chosen] < TAU - 1e-12)
    return int(bad.sum())


def main():
    k, seconds, seed, scale = int(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4])
    size = 1 << k
    alpha = k2_alpha(k)
    rng = np.random.default_rng(seed)
    free = [F for F in range(size - 1)]  # last cell is junk
    reps = 20000

    def build(theta):
        agree, dis = np.zeros(size), np.zeros(size)
        agree[free] = np.exp(theta[0::2])
        dis[free] = np.exp(theta[1::2])
        return agree, dis

    def score(theta, sd=7):
        agree, dis = build(theta)
        return rate(agree, dis, k, alpha, reps, sd)

    best = None
    started = time.time()
    while time.time() - started < seconds:
        if best is None or rng.random() < 0.05:
            theta = np.empty(2 * len(free))
            theta[0::2] = np.log(scale) + rng.normal(0, 1.5, len(free))
            theta[1::2] = np.log(scale) + rng.normal(0, 1.5, len(free)) - rng.uniform(0, 8, len(free))
            theta[0] = np.log(scale * 3)
            theta[1] = -30.0  # x's cell agrees
            if best is not None:
                pass
            cur = (score(theta), theta)
            if best is None or cur[0] > best[0]:
                best = cur
            continue
        step = 10 ** rng.uniform(-2.5, -0.3)
        theta = best[1].copy()
        mask = rng.random(theta.shape) < rng.uniform(0.05, 0.5)
        theta[mask] += rng.normal(0, step, mask.sum())
        theta[1] = -30.0
        theta = np.clip(theta, -30.0, np.log(8 * scale))
        s = score(theta)
        if s >= best[0]:
            best = (s, theta)
    agree, dis = build(best[1])
    fresh_reps = 400000
    hits = rate(agree, dis, k, alpha, fresh_reps, 12345 + seed)
    lo, hi = wilson(hits, fresh_reps)
    res = dict(k=k, scale=scale, seed=seed, search_rate=best[0] / reps, fresh_rate=hits / fresh_reps, ci99=[lo, hi],
               fresh_reps=fresh_reps, agree=agree.tolist(), dis=dis.tolist())
    (OUT / f"k4_opt_k{k}_s{int(scale)}_seed{seed}.json").write_text(json.dumps(res))
    print(json.dumps({x: res[x] for x in ("k", "scale", "seed", "search_rate", "fresh_rate", "ci99")}))


if __name__ == "__main__":
    main()
