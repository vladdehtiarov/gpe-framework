"""
Fast exact simulator for the hub family (see greedy_bipartite.hub_table for the table). Poisson cells (N is large, the
junk cell absorbs the rest). Error = greedy ever picks a literal of side B (every set with a B literal and a0 is bad,
and so is everything above it). Only masks over A minus a0 are needed, so k up to 20 and a up to 14 is cheap.
Tie rule as in CertifiedGPE: largest n, then largest K/n, then lowest index (A before B).
"""
import math
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.stats import binom

sys.path.insert(0, str(Path(__file__).resolve().parent))
TAU = 0.95


@lru_cache(maxsize=8)
def kmin_table(n_cap, alpha):
    n = np.arange(n_cap + 1)
    table = np.zeros(n_cap + 1, dtype=np.int64)
    table[1:] = binom.isf(alpha, n[1:], TAU).astype(np.int64) + 1
    table[0] = 1
    return table


def zeta(x, bits):
    """Subset sums over the last axis (length 2^bits)."""
    x = x.copy()
    for b in range(bits):
        step = 1 << b
        v = x.reshape(x.shape[:-1] + (-1, 2, step))
        v[..., 1, :] += v[..., 0, :]
    return x


def hub_means(a, M0, B, r, s, eps, cm=0.0, cg=0.0):
    """Mean vectors over masks F' of A' = A minus a0: u (good cells of A seen through a0), g (b's good), w (b's poison)."""
    bits = a - 1
    size = 1 << bits
    pop = np.array([bin(F).count("1") for F in range(size)])

    def m_of(F, hub):  # mass of a cell inside A: F' plus optionally the hub
        sz = pop[F] + (1 if hub else 0)
        if sz == 0:
            return M0
        if sz == 1:
            return 0.0
        return B * r ** (sz - 2) * math.exp(cm * (sz - 2) ** 2 / a)

    kappa = (1 - (TAU - eps)) / (TAU - eps)
    u = np.array([m_of(F, False) + m_of(F, True) for F in range(size)])
    g = np.array([0.0 if F == 0 else s * B * r ** (pop[F] - 1) * math.exp(cg * (pop[F] - 1) ** 2 / a) for F in range(size)])
    w = np.array([kappa * (m_of(F, True) + m_of(F, False) + g[F]) for F in range(size)])
    return u, g, w


def free_means(a, M0, B, r, s, eps, cm=0.0, cg=0.0):
    """
    Hub-less variant: A has a literals, every b in B is bad whatever else the set contains (its singleton cell is poison).
    Cells over masks of A: c (good), g (b's good cells, Q non-empty), w (b's poison cells, Q any).
    """
    size = 1 << a
    pop = np.array([bin(F).count("1") for F in range(size)])
    kappa = (1 - (TAU - eps)) / (TAU - eps)

    def m_of(F):
        sz = pop[F]
        if sz == 0:
            return M0
        if sz == 1:
            return 0.0
        return B * r ** (sz - 2) * math.exp(cm * (sz - 2) ** 2 / a)

    c = np.array([m_of(F) for F in range(size)])
    g = np.array([0.0 if F == 0 else s * B * r ** (pop[F] - 1) * math.exp(cg * (pop[F] - 1) ** 2 / a) for F in range(size)])
    w = np.array([kappa * (c[F] + g[F]) for F in range(size)])
    return c, g, w


def hub_rate(k, a, means, reps, seed, alpha, chunk=4000, n_cap=None, hub=True):
    """Returns (hits, reps); hits = replicates in which greedy picks a B literal at some step."""
    u, g, w = means
    bits = a - 1 if hub else a
    size = 1 << bits
    nb = k - a
    rng = np.random.default_rng(seed)
    n_cap = n_cap or int(6 * (u.sum() + nb * (g.sum() + w.sum())) + 1000)
    table = kmin_table(n_cap, alpha)
    pop = np.array([bin(F).count("1") for F in range(size)])
    hits = 0
    done = 0
    while done < reps:
        m = min(chunk, reps - done)
        idx = np.arange(m)
        n_a = zeta(rng.poisson(u, size=(m, size)), bits)
        G = np.stack([zeta(rng.poisson(g, size=(m, size)), bits) for _ in range(nb)], axis=1) if nb else None
        W = np.stack([zeta(rng.poisson(w, size=(m, size)), bits) for _ in range(nb)], axis=1) if nb else None
        # Step 0: the singleton children all have n = x's cell, K = n. Pass if enough; literal 0 (the hub) wins the tie.
        n0 = n_a[:, 0]
        ok = np.minimum(n0, n_cap) >= 0
        alive = n0 >= 0
        if hub:
            alive &= (n0 <= n_cap) & (table[np.minimum(n0, n_cap)] <= n0)
        P = np.zeros(m, dtype=np.int64)  # mask over A'
        error = np.zeros(m, dtype=bool)
        for step in range(bits + 1):
            # candidates: A' literals not in P (index 1..a-1), then B literals (index a..k-1)
            cand_n, cand_K = [], []
            for j in range(bits):
                inside = (P >> j) & 1
                T = P | (1 << j)
                nj = n_a[idx, T]
                cand_n.append(np.where(inside == 1, -1, nj))
                cand_K.append(np.where(inside == 1, -1, nj))
            for b in range(nb):
                nb_cov = n_a[idx, P]
                Gb = G[idx, b, P]
                Wb = W[idx, b, P]
                cand_n.append(nb_cov + Gb + Wb)
                cand_K.append(nb_cov + Gb)
            cn = np.stack(cand_n, axis=1)
            cK = np.stack(cand_K, axis=1)
            cnc = np.clip(cn, 0, n_cap)
            cKc = np.minimum(cK, cnc)
            passed = (cn > 0) & (cK >= 0) & (cKc >= table[cnc])
            score = np.where(passed, cn + 0.5 * cK / np.maximum(cn, 1), -1.0)
            best = np.argmax(score, axis=1)
            moved = passed.any(axis=1) & alive
            picked_b = moved & (best >= bits)
            error |= picked_b
            alive &= moved & ~picked_b
            upd = alive & (best < bits)
            P = np.where(upd, P | (1 << np.minimum(best, bits - 1)), P)
            if not alive.any():
                break
        hits += int(error.sum())
        done += m
    return hits, reps


def wilson(hits, n, z=2.5758):
    p = hits / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


if __name__ == "__main__":
    k, a = int(sys.argv[1]), int(sys.argv[2])
    M0, B, r, s = map(float, sys.argv[3:7])
    alpha = 0.05 / (k * (k + 1) / 2)
    import time
    t0 = time.time()
    h, n = hub_rate(k, a, hub_means(a, M0, B, r, s, 1e-6), 20000, 0, alpha)
    print(h / n, wilson(h, n), time.time() - t0)
