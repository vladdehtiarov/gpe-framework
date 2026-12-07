"""
Hill climbing over the free family (greedy_lazy.free_cg) at the level delta / (k(k+1)/2), with the lazy simulator.

The search keeps the luckiest evaluation, so its rate is biased upward; the best point is rerun on fresh replicates.

Run: python experiments/greedy_lazy_search.py K SECONDS SEED
Output: experiments/results_greedy/lazy_search_k{K}_seed{SEED}.json
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from greedy_lazy import free_cg, simulate, wilson  # noqa: E402

OUT = Path(__file__).resolve().parent / "results_greedy"


def rate(k, p, reps, seed):
    alpha = 0.05 / (k * (k + 1) / 2)
    c, g = free_cg(p["a"], p["M0"], p["B"], p["r"], p["s"], p["cm"], p["cg"])
    if max(np.max(c), np.max(g)) * 2 ** p["a"] > 5e7:  # keeps the K_min table small
        return 0.0
    h, n = simulate(k, p["a"], c, g, alpha, reps, seed)
    return h / n


def main():
    k, seconds, seed = int(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3])
    rng = np.random.default_rng(seed)
    best, started, evals = None, time.time(), 0
    while time.time() - started < seconds:
        if best is None or rng.random() < 0.15:
            p = dict(a=int(rng.integers(max(3, k // 3), k)), M0=10 ** rng.uniform(1.5, 4), B=10 ** rng.uniform(0.5, 3.5),
                     r=10 ** rng.uniform(-0.5, 0.5), s=10 ** rng.uniform(-0.3, 1), cm=rng.normal(0, 0.5),
                     cg=rng.normal(0, 0.5))
        else:
            p = dict(best[1])
            for key in ("M0", "B", "r", "s"):
                if rng.random() < 0.5:
                    p[key] *= 10 ** rng.normal(0, 0.1)
            for key in ("cm", "cg"):
                if rng.random() < 0.4:
                    p[key] += rng.normal(0, 0.15)
            if rng.random() < 0.2:
                p["a"] = int(np.clip(p["a"] + rng.choice([-1, 1]), 2, k - 1))
        value = rate(k, p, 20000, int(rng.integers(1 << 30)))
        evals += 1
        if best is None or value > best[0]:
            best = (value, p)
            print(k, round(time.time() - started), round(value, 4), {a: (round(v, 3) if isinstance(v, float) else v)
                                                                       for a, v in p.items()}, flush=True)
    alpha = 0.05 / (k * (k + 1) / 2)
    c, g = free_cg(best[1]["a"], best[1]["M0"], best[1]["B"], best[1]["r"], best[1]["s"], best[1]["cm"], best[1]["cg"])
    h, n = simulate(k, best[1]["a"], c, g, alpha, 1_000_000, seed + 10_000)
    lo, hi = wilson(h, n)
    out = dict(k=k, seed=seed, evals=evals, search_rate=best[0], params=best[1], fresh_rate=h / n,
               fresh_ci99=[lo, hi], fresh_reps=n, delta=0.05)
    OUT.mkdir(exist_ok=True)
    (OUT / f"lazy_search_k{k}_seed{seed}.json").write_text(json.dumps(out, indent=1))
    print("FRESH", k, h / n, (lo, hi), flush=True)


if __name__ == "__main__":
    main()
