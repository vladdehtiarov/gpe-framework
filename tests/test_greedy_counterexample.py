"""The fast simulator stands in for CertifiedGPE, so it has to behave like it."""

import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import beta

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "experiments"))

from greedy_counterexample import (  # noqa: E402
    TAU,
    error_rate,
    full_alpha,
    greedy_run,
    k2_alpha,
    min_agreeing,
    shortest_run,
    subset_sum,
    true_precision,
)
from gpe import CertifiedGPE  # noqa: E402
from gpe.certified import lower_bound  # noqa: E402


class Stub:
    """Only what the search functions of CertifiedGPE read from self."""

    min_precision = TAU
    interval = "clopper_pearson"


def test_threshold_table_agrees_with_the_library_bound():
    alpha = 0.01
    table = min_agreeing(400, alpha)
    for n in (1, 5, 60, 90, 200, 400):
        K = int(table[n])
        if K <= n:
            assert lower_bound(K, n, alpha, "clopper_pearson") >= TAU
        if K - 1 >= 1:
            assert lower_bound(K - 1, n, alpha, "clopper_pearson") < TAU


def test_subset_sum_by_brute_force():
    rng = np.random.default_rng(0)
    k = 5
    values = rng.integers(0, 50, (3, 1 << k))
    out = subset_sum(values, k)
    for mask in range(1 << k):
        expected = sum(values[:, f] for f in range(1 << k) if f & ~mask == 0)
        assert np.array_equal(out[:, mask], expected)


def test_true_precision_of_a_hand_table():
    mass = np.array([0.5, 0.25, 0.25, 0.0])
    q = np.array([1.0, 0.5, 1.0, 0.0])
    p = true_precision(mass, q, 2)
    assert p[0] == 1.0
    assert p[1] == pytest.approx((0.5 + 0.125) / 0.75)
    assert p[3] == pytest.approx((0.5 + 0.125 + 0.25) / 1.0)


@pytest.mark.parametrize("k", [3, 5])
def test_greedy_simulator_matches_the_library_search(k):
    """Same rows, same level: the dropped literals must be the same as in _search_greedy."""
    rng = np.random.default_rng(k)
    N, alpha = 1500, 0.002
    table = min_agreeing(N, alpha)
    level = lambda size: alpha
    admissible = lambda lower: lower >= TAU
    compared = moved = 0
    for _ in range(150):
        probs = rng.dirichlet(np.full(1 << k, 0.4))
        q = rng.uniform(0.97, 1.0, 1 << k)
        cells = rng.choice(1 << k, N, p=probs)
        agrees = rng.random(N) < q[cells]
        matrix = np.column_stack([(cells >> j) & 1 == 0 for j in range(k)])
        found = CertifiedGPE._search_greedy(Stub(), matrix, agrees, k, level, admissible)
        K = subset_sum(np.bincount(cells[agrees], minlength=1 << k)[None], k)
        n = subset_sum(np.bincount(cells, minlength=1 << k)[None], k)
        mask = int(greedy_run(n, K, k, table)[0])
        expected = 0 if found is None else sum(1 << j for j in range(k) if j not in found[0])
        # Coverage ties can be broken differently only when their ratios tie as well
        assert n[0, mask] == n[0, expected] and K[0, mask] == K[0, expected]
        compared += 1
        moved += expected != 0
    assert compared == 150 and moved > 30


def test_shortest_simulator_finds_a_rule_of_the_library_length():
    k, N, alpha = 4, 1500, 0.002
    rng = np.random.default_rng(1)
    table = min_agreeing(N, alpha)
    popcount = np.array([bin(m).count("1") for m in range(1 << k)])
    for _ in range(100):
        probs = rng.dirichlet(np.full(1 << k, 0.4))
        q = rng.uniform(0.93, 1.0, 1 << k)
        cells = rng.choice(1 << k, N, p=probs)
        agrees = rng.random(N) < q[cells]
        K = subset_sum(np.bincount(cells[agrees], minlength=1 << k)[None], k)
        n = subset_sum(np.bincount(cells, minlength=1 << k)[None], k)
        mask = int(shortest_run(n, K, k, table)[0])
        ok = [m for m in range(1, (1 << k) - 1) if n[0, m] > 0 and K[0, m] >= table[n[0, m]]]
        if ok:
            assert popcount[mask] == max(popcount[m] for m in ok)
        else:
            assert mask == 0


def test_full_family_level_never_exceeds_delta_on_a_boundary_table():
    """Corollary 2.1 in the simulator's own terms, on a table built to be hard."""
    k, N = 5, 5000
    rng = np.random.default_rng(0)
    table = min_agreeing(N, full_alpha(k))
    size = 1 << k
    mass = np.full(size, 1 / size)
    q = np.full(size, TAU - 0.002)
    rate, _ = error_rate(mass, q, k, N, table, rng, 20000)
    assert rate <= 0.05 + 3 * (0.05 * 0.95 / 20000) ** 0.5


def test_exhaustive_is_no_safer_than_greedy_at_the_same_level():
    """All subsets of one level sit at the boundary: looking at more of them cannot err less."""
    k, N = 8, 20000
    rng = np.random.default_rng(0)
    table = min_agreeing(N, k2_alpha(k))
    size = 1 << k
    popcount = np.array([bin(m).count("1") for m in range(size)])
    mass = np.where(popcount == 4, 1.0, 1e-6)
    mass = mass / mass.sum()
    q = np.full(size, TAU - 0.0005)
    rate_shortest, _ = error_rate(mass, q, k, N, table, rng, 20000, shortest_run)
    rate_greedy, _ = error_rate(mass, q, k, N, table, rng, 20000, greedy_run)
    assert rate_shortest >= rate_greedy
