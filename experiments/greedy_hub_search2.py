"""Hill climbing over the hub family with the fast simulator. Usage: greedy_hub_search2.py K SECONDS SEED [REPS]"""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from greedy_hub_fast import free_means, hub_means, hub_rate, wilson  # noqa: E402

OUT = Path(__file__).resolve().parent / "results_greedy"


def main():
    k, seconds, seed = int(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3])
    reps = int(sys.argv[4]) if len(sys.argv) > 4 else 4000
    hub = not (len(sys.argv) > 5 and sys.argv[5] == 'free')
    maker = hub_means if hub else free_means
    alpha = 0.05 / (k * (k + 1) / 2)
    rng = np.random.default_rng(seed)
    best, log, started = None, [], time.time()
    a_max = min(k - 1, 13)
    # (free variant: a up to 12)
    while time.time() - started < seconds:
        if best is None or rng.random() < 0.2:
            p = dict(a=int(rng.integers(4, a_max + 1)), M0=10 ** rng.uniform(2.5, 4.5), B=10 ** rng.uniform(0.5, 3.5),
                     r=10 ** rng.uniform(-0.7, 0.5), s=10 ** rng.uniform(0, 1), cm=rng.normal(0, 0.5), cg=rng.normal(0, 0.5))
        else:
            p = dict(best[1])
            for key in ("M0", "B", "r", "s"):
                if rng.random() < 0.6:
                    p[key] *= 10 ** rng.normal(0, 0.12)
            for key in ("cm", "cg"):
                if rng.random() < 0.4:
                    p[key] += rng.normal(0, 0.15)
            p["s"] = max(p["s"], 0.5)
            if rng.random() < 0.15:
                p["a"] = int(np.clip(p["a"] + rng.choice([-1, 1]), 4, a_max))
        h, n = hub_rate(k, p["a"], maker(p["a"], p["M0"], p["B"], p["r"], p["s"], 1e-6, p["cm"], p["cg"]), reps,
                        int(rng.integers(1 << 30)), alpha, hub=hub)
        log.append((h / n, p))
        if best is None or h / n > best[0]:
            best = (h / n, p)
            print(k, round(time.time() - started), h / n, p, flush=True)
    top = sorted(log, key=lambda v: -v[0])[:15]
    (OUT / f"{'hub2' if hub else 'free2'}_search_k{k}_seed{seed}.json").write_text(json.dumps(top, indent=1))


if __name__ == "__main__":
    main()
