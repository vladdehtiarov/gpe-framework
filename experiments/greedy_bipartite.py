"""
Structured attack on greedy search at the level delta / (k(k+1)/2): a bipartite poison family.

Literals 0..a-1 form side A, the rest side B. A cell is the set F of failed literals. Cells inside A are
good (the model agrees); every cell F = {b} + Q with b in B and a non-empty Q inside A is poison (the model disagrees);
single-literal cells have no mass (as in k2_counterexample, this keeps the tree path k long). A set T of dropped literals
is then bad when it contains a literal of B together with a literal of A. Greedy walks inside A through good children,
so at every state it also tests (k - a) bad children, each with true precision tau - eps. The path is random because
the good children of a state have near-tied coverage.

Run: python -m experiments.greedy_bipartite
Output: experiments/results_greedy/bipartite_*.json
"""

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from greedy_counterexample import TAU, greedy_run, k2_alpha, subset_sum, true_precision  # noqa: E402


def min_agreeing_upto(n_max, alpha, tau=TAU):
    """Like greedy_counterexample.min_agreeing, but only for n <= n_max (counts beyond are clipped)."""
    from scipy.stats import binom
    table = np.zeros(n_max + 1, dtype=np.int64)
    table[0] = 1
    K = 1
    for n in range(1, n_max + 1):
        K = max(K, 1)
        while K <= n and binom.sf(K - 1, n, tau) > alpha:
            K += 1
        table[n] = K
    return table


def bipartite_table(k, a, N, M0, B, r, eps, tau=TAU, poison_q=0.0):
    """
    Expected counts (not probabilities) of every cell; returns mass (sums to 1), q (share of agreement per cell).
    M0: expected count of x's cell. B, r: good cell of size s >= 2 inside A has expected count B * r**(s-2).
    Poison weights solve: every set P + {b}, |P| = v, has precision exactly tau - eps.
    """
    size = 1 << k
    count = np.zeros(size)
    q = np.ones(size)
    count[0] = M0
    A_mask = (1 << a) - 1
    base = {s: B * r ** (s - 2) for s in range(2, a + 1)}
    for F in range(1, 1 << a):
        s = bin(F).count("1")
        if s >= 2:
            count[F] = base[s]
    kappa = (1 - (tau - eps)) / (tau - eps)
    w = {}  # w[s]: expected count of a poison cell of size s
    for v in range(1, a + 1):
        n_P = M0 + sum(math.comb(v, s) * base[s] for s in range(2, v + 1))
        d = kappa * n_P
        w[v + 1] = d - sum(math.comb(v, qq) * w[qq + 1] for qq in range(1, v))
        if w[v + 1] < 0:
            return None
    for b in range(a, k):
        for Q in range(1, 1 << a):
            cell = (1 << b) | Q
            count[cell] = w[bin(Q).count("1") + 1]
            q[cell] = poison_q
    total = count.sum()
    if total > N:
        return None
    count[size - 1] += N - total  # junk, never inside a tested region
    return count / N, q


def run(mass, q, k, N, alpha, reps, seed, chunk=2000, n_cap=None):
    rng = np.random.default_rng(seed)
    n_cap = n_cap or int(min(N, 6 * max(1, (mass[:-1] * N).sum())))
    table = min_agreeing_upto(n_cap, alpha)
    cells = np.concatenate([mass * q, mass * (1 - q)])
    cells = cells / cells.sum()
    truth = true_precision(mass, q, k)
    bad = 0
    nontrivial = 0
    paths = np.zeros(k + 1)
    done = 0
    while done < reps:
        m = min(chunk, reps - done)
        counts = rng.multinomial(N, cells, size=m)
        size = 1 << k
        K = subset_sum(counts[:, :size], k)
        n = K + subset_sum(counts[:, size:], k)
        n = np.minimum(n, n_cap)
        K = np.minimum(K, n)
        chosen = greedy_run(n, K, k, table)
        bad += int(((chosen != 0) & (truth[chosen] < TAU - 1e-12)).sum())
        nontrivial += int((chosen != 0).sum())
        done += m
    return bad / reps, nontrivial / reps


if __name__ == "__main__":
    import time
    k, a = int(sys.argv[1]), int(sys.argv[2])
    N = int(sys.argv[3])
    M0, B, r, eps = map(float, sys.argv[4:8])
    t = bipartite_table(k, a, N, M0, B, r, eps)
    if t is None:
        print("infeasible")
        sys.exit()
    t0 = time.time()
    print(run(*t[:2], k, N, k2_alpha(k), 4000, 0), time.time() - t0)


def hub_table(k, a, N, M0, B, r, s, eps, tau=TAU):
    """
    Hub design. Literal 0 is the hub a0 (greedy takes it first: all singleton children tie, the lowest index wins).
    Side A = literals 0..a-1 with good cells; every b in B (literals a..k-1) is bad exactly when the set contains
    a0 and b: such a set has precision tau - eps for every P. b also has good cells of its own, s times the size of
    an A literal's, so that when a bad child passes it also has the largest coverage.
    Counts in expected rows (not probabilities); returns mass (sums to 1) and q.
    """
    size = 1 << k
    count = np.zeros(size)
    q = np.ones(size)
    count[0] = M0
    m = {}
    for F in range(1 << a):
        sz = bin(F).count("1")
        if sz >= 2:
            m[F] = B * r ** (sz - 2)
            count[F] = m[F]
    kappa = (1 - (tau - eps)) / (tau - eps)
    others = [1 << j for j in range(1, a)]
    for Qp in range(0, 1 << a, 2):  # subsets of A without the hub (bit 0 clear)
        szq = bin(Qp).count("1")
        g = s * B * r ** (szq - 1) if szq >= 1 else 0.0
        w = kappa * (m.get(Qp | 1, 0.0) + (M0 if Qp == 0 else m.get(Qp, 0.0)) + g)
        for b in range(a, k):
            if g > 0:
                count[(1 << b) | Qp] = g
            count[(1 << b) | Qp | 1] = w
            q[(1 << b) | Qp | 1] = 0.0
    total = count.sum()
    if total > N:
        return None
    count[size - 1] += N - total
    return count / N, q


def diagnose(mass, q, k, N, alpha, reps, seed, chunk=2000):
    """Per step of greedy: tests made, bad tests passed (any), bad child chosen; ratio to alpha per test."""
    rng = np.random.default_rng(seed)
    n_cap = int(min(N, 6 * max(1, (mass[:-1] * N).sum())))
    table = min_agreeing_upto(n_cap, alpha)
    cells = np.concatenate([mass * q, mass * (1 - q)])
    cells = cells / cells.sum()
    truth = true_precision(mass, q, k)
    size = 1 << k
    stats = np.zeros((k, 4))  # tests, bad passes, bad chosen, steps reached
    done = 0
    while done < reps:
        m = min(chunk, reps - done)
        counts = rng.multinomial(N, cells, size=m)
        K = subset_sum(counts[:, :size], k)
        n = np.minimum(K + subset_sum(counts[:, size:], k), n_cap)
        K = np.minimum(K, n)
        index = np.arange(m)
        passed = K >= table[n]
        current = np.zeros(m, dtype=np.int64)
        alive = np.ones(m, dtype=bool)
        for step in range(k - 1):
            cand = current[:, None] | (1 << np.arange(k))
            valid = (cand != current[:, None])
            valid &= alive[:, None]
            ps = passed[index[:, None], cand] & (n[index[:, None], cand] > 0) & valid
            isbad = truth[cand] < TAU - 1e-12
            stats[step, 0] += valid.sum()
            stats[step, 1] += (ps & isbad).any(axis=1).sum()
            stats[step, 3] += alive.sum()
            n_c = n[index[:, None], cand].astype(float)
            K_c = K[index[:, None], cand].astype(float)
            score = np.where(ps, n_c + (K_c / np.maximum(n_c, 1)) * 0.5, -1)
            best = np.argmax(score, axis=1)
            moves = ps.any(axis=1) & alive
            chosen_bad = isbad[index, best] & moves
            stats[step, 2] += chosen_bad.sum()
            current[moves] = cand[index[moves], best[moves]]
            alive &= moves
        done += m
    return stats / reps


def describe(stats, alpha):
    for step, (tests, bp, cb, reach) in enumerate(stats):
        if reach > 0:
            print(f"step {step}: reach {reach:.3f} tests {tests/reach if reach else 0:.1f} P(some bad passes) {bp:.4f} "
                  f"P(bad chosen) {cb:.4f}  (tests*alpha*reach = {tests*alpha:.4f})")
