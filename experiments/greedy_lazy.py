"""
Lazy exact simulator for the free family of greedy_hub_fast (no hub), cost O(k^2) per replicate instead of 2^a.

Literals A (a of them) and B (k - a). A cell is the set of failed literals. Cells inside A agree with the model; a
cell with exactly one B literal b and s literals of A holds g[s] agreeing and w[s] = kappa * (c[s] + g[s])
disagreeing rows, so every set P + {b} (P inside A) has true precision tau - eps and every set inside A has 1.
Cells with two or more B literals never lie in a region greedy tests before it errs, so they are left out.
c[s]: mean count of an A-cell with s literals (c[0] is x's own cell). Counts are Poisson (large N).

Greedy only ever needs, at state P, the counts of the regions of P + {j}. Those are sums over cells Q + {j} with Q
inside P; when P grows by literal c, each sum gains the cells that contain c, which are fresh and independent.
So the simulator keeps one running count per literal and draws only the new cells.

Error: greedy picks a B literal at some step (every superset of a bad set here is bad too).
Tie rule as in CertifiedGPE: largest n, then largest K/n, then lowest index (A before B).

Run: python experiments/greedy_lazy.py
"""

import math

import numpy as np
from scipy.stats import binom

TAU = 0.95


class KminTable:
    """K_min(n): least K with P(Bin(n, tau) >= K) <= alpha, grown on demand."""

    def __init__(self, alpha):
        self.alpha = alpha
        self.table = np.zeros(1, dtype=np.int64)
        self.table[0] = 1

    def __call__(self, n):
        top = int(n.max())
        if top >= len(self.table):
            size = max(top + 1, 2 * len(self.table))
            grid = np.arange(size)
            t = np.zeros(size, dtype=np.int64)
            t[1:] = binom.isf(self.alpha, grid[1:], TAU).astype(np.int64) + 1
            t[0] = 1
            self.table = t
        return self.table[n]


def level_means(c, g, a, eps=1e-6):
    """Per step t (|P| = t before the move): mean of the new cells added to each running count."""
    kappa = (1 - (TAU - eps)) / (TAU - eps)
    c = np.asarray(c, float)
    g = np.asarray(g, float)
    w = kappa * (c + g[: len(c)] if len(g) >= len(c) else c + np.pad(g, (0, len(c) - len(g))))
    binoms = [[math.comb(t, s) for s in range(t + 1)] for t in range(a + 1)]

    def lvl(v, t, shift):
        return sum(binoms[t][s] * v[s + shift] for s in range(t + 1) if s + shift < len(v))

    add_A = np.array([lvl(c, t, 2) for t in range(a)])  # for an unchosen A literal j: cells Q + {chosen, j}
    add_G = np.array([lvl(g, t, 1) for t in range(a)])  # for b: cells Q + {chosen} + {b}, agreeing
    add_W = np.array([lvl(w, t, 1) for t in range(a)])
    return dict(c0=c[0], c1=c[1], g0=g[0], w0=w[0], add_A=add_A, add_G=add_G, add_W=add_W)


def choose(nP, X, G, W, free, alive, kmin):
    """
    One step of the greedy loop for many replicates. nP: count of the current region; X[:, j]: rows that fail only
    A literal j among the dropped set plus j; G, W: agreeing and other rows of b's cells. Returns which replicates
    move to an A literal, which pick a B literal, and the A literal picked.
    Score as in CertifiedGPE: largest n, then largest K/n, then lowest index; A literals (K/n = 1) come before B.
    """
    rows = np.arange(len(nP))
    nA = nP[:, None] + X
    nB = nP[:, None] + G + W
    KB = nP[:, None] + G
    passA = free & (nA > 0) & (nA >= kmin(nA))
    passB = (nB > 0) & (KB >= kmin(nB))
    sA = np.where(passA, nA + 0.5, -1.0)
    sB = np.where(passB, nB + 0.5 * KB / np.maximum(nB, 1), -1.0)
    bestA = np.argmax(sA, axis=1)
    bestB = np.argmax(sB, axis=1)
    vA = sA[rows, bestA]
    vB = sB[rows, bestB]
    moveB = alive & (vB > vA) & (vB >= 0)
    moveA = alive & ~moveB & (vA >= 0)
    return moveA, moveB, bestA


def simulate(k, a, c, g, alpha, reps, seed, chunk=20000, eps=1e-6, per_step=False):
    """Returns (errors, reps) and, with per_step, the error count by step."""
    nb = k - a
    lm = level_means(c, g, a, eps)
    kmin = KminTable(alpha)
    rng = np.random.default_rng(seed)
    errors = 0
    steps = np.zeros(a + 1, dtype=np.int64)
    done = 0
    while done < reps:
        R = min(chunk, reps - done)
        nP = rng.poisson(lm["c0"], R)
        X = rng.poisson(lm["c1"], (R, a))
        G = rng.poisson(lm["g0"], (R, nb))
        W = rng.poisson(lm["w0"], (R, nb))
        free = np.ones((R, a), dtype=bool)
        alive = np.ones(R, dtype=bool)
        err = np.zeros(R, dtype=bool)
        rows = np.arange(R)
        for t in range(a + 1):
            moveA, moveB, bestA = choose(nP, X, G, W, free, alive, kmin)
            err |= moveB
            steps[t] += int(moveB.sum())
            alive = moveA
            if t == a or not alive.any():
                break
            # move: P gains literal bestA; running counts gain fresh cells that contain it
            chosen = bestA
            nP = np.where(alive, nP + X[rows, chosen], nP)
            free[rows[alive], chosen[alive]] = False
            X = X + rng.poisson(lm["add_A"][t], (R, a))
            G = G + rng.poisson(lm["add_G"][t], (R, nb))
            W = W + rng.poisson(lm["add_W"][t], (R, nb))
        errors += int(err.sum())
        done += R
    return (errors, reps, steps) if per_step else (errors, reps)


def free_cg(a, M0, B, r, s, cm=0.0, cg=0.0):
    """The free_means family of greedy_hub_fast, as per-level means."""
    c = [M0, 0.0] + [B * r ** (q - 2) * math.exp(cm * (q - 2) ** 2 / a) for q in range(2, a + 1)]
    g = [0.0] + [s * B * r ** (q - 1) * math.exp(cg * (q - 1) ** 2 / a) for q in range(1, a + 1)]
    return c, g


def wilson(hits, n, z=2.5758):
    p = hits / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


if __name__ == "__main__":
    import time

    for k, a, M0, B, r, s in [(12, 8, 300, 300, 1.0, 1.5), (16, 10, 300, 300, 1.0, 1.5)]:
        alpha = 0.05 / (k * (k + 1) / 2)
        t0 = time.time()
        h, n = simulate(k, a, *free_cg(a, M0, B, r, s), alpha, 100000, 1)
        print(k, a, h / n, wilson(h, n), round(time.time() - t0, 1))
