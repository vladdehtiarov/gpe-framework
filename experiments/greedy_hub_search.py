"""Random + hill-climbing search over the parameters of the hub family (greedy_bipartite.hub_table)."""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from greedy_bipartite import hub_table, run  # noqa: E402
from greedy_counterexample import k2_alpha  # noqa: E402

OUT = Path(__file__).resolve().parent / "results_greedy"


def main():
    k = int(sys.argv[1])
    seconds = float(sys.argv[2])
    seed = int(sys.argv[3])
    reps = int(sys.argv[4]) if len(sys.argv) > 4 else 3000
    N = 10 ** 9
    rng = np.random.default_rng(seed)
    best = None
    started = time.time()
    log = []
    while time.time() - started < seconds:
        if best is None or rng.random() < 0.3:
            p = dict(a=int(rng.integers(3, min(k - 1, 8) + 1)), M0=10 ** rng.uniform(2.5, 4.5),
                     B=10 ** rng.uniform(0.5, 3.5), r=10 ** rng.uniform(-0.5, 0.7), s=10 ** rng.uniform(0, 1))
        else:
            p = dict(best[1])
            for key in ("M0", "B", "r", "s"):
                if rng.random() < 0.6:
                    p[key] *= 10 ** rng.normal(0, 0.15)
            p["s"] = max(p["s"], 0.5)
            if rng.random() < 0.15:
                p["a"] = int(np.clip(p["a"] + rng.choice([-1, 1]), 3, min(k - 1, 8)))
        t = hub_table(k, p["a"], N, p["M0"], p["B"], p["r"], p["s"], 1e-6)
        if t is None:
            continue
        rate, _ = run(*t, k, N, k2_alpha(k), reps, int(rng.integers(1 << 30)))
        log.append((rate, p))
        if best is None or rate > best[0]:
            best = (rate, p)
            print(k, round(time.time() - started), rate, p, flush=True)
    top = sorted(log, key=lambda v: -v[0])[:10]
    (OUT / f"hub_search_k{k}_seed{seed}.json").write_text(json.dumps(top, indent=1))


if __name__ == "__main__":
    main()
