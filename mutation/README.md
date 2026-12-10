# Mutation check of the Python package

`run_mutation.py` applies 34 small, one-place changes ("mutants") to a temporary copy of `gpe/` and runs
the eight library test files against each copy (`test_assumption_counterexamples`, `test_certified`,
`test_core`, `test_facts`, `test_metrics`, `test_robustness`, `test_tree_utils`, `test_variants`). `gpe/` is
never modified, and the directory is not part of the installed package. For the C port see
`edge/mutation/`.

The copy sits in a temporary directory next to a copy of `tests/`, pytest runs there with `PYTHONPATH`
pointing at it, and the script checks before every run that `import gpe` resolves to the mutated copy.
A mutant counts as detected when at least one test fails or errors; a mutant that does not import is
reported as `invalid`. The unmodified copy has to pass first.

    .venv/bin/python mutation/run_mutation.py                 # all mutants, writes mutation/results.csv, about 10 minutes
    .venv/bin/python mutation/run_mutation.py P01 P22         # some of them
    .venv/bin/python mutation/run_mutation.py --with-edge     # survivors also run tests/test_edge_ports.py

`results.csv`: id, file, description, `detected`, number of failing or erroring tests (parametrised cases
count separately), the test functions that failed, and with `--with-edge` whether the differential tests
of the C port, which call this package, notice a survivor. The mutants are the list `MUTANTS` in the
script, each as the exact text replaced and its replacement.

They cover the confidence bounds (Clopper-Pearson level and tail), the budget splits (uniform, layered,
chain, tree-wide family totals), `confidence_bound_valid` and `guarantee`, float32 rounding of thresholds,
the routing of missing values, merging of conditions, the greedy tie-break and stop rule, the precision of
an empty region, GPE-IT, the compiled table (storage, bit masks), the JSON round trip, the exact and chain
searches, and path reachability.

## Result

33 of 34 detected. The count is of this script, not a statement about all possible bugs; the mutants are
chosen by hand, not sampled, and combinations are not tried.

The first run, on the tests as they were, detected 26 and left 8 alive: P08, P09, P10, P22, P23, P25, P26
and P33. Seven of them were real gaps and each now has a test, added together with this table:

| Mutant | What it changes | Test added |
|---|---|---|
| P08 | chain family size k instead of k - 1 in the certificate | `TestFamilyAccounting::test_family_size_in_the_certificate` |
| P09 | tree-wide family total leaves out leaves with two literals | `TestFamilyAccounting::test_simultaneous_levels_count_only_leaves_with_two_literals` (a tree whose leaves have 1, 2 and 2 literals; the depth-7 tree of the other tests has no leaf with exactly two) |
| P10 | `n_leaves` counts leaves with fewer than two literals | the same test, layered scheme |
| P22 | greedy pruning breaks a tie toward the later literal | `TestPruningBoundaries::test_greedy_tie_removes_the_earlier_literal` (exact tie, points at +-1) |
| P23 | pruning needs precision > tau instead of >= tau | `TestPruningBoundaries::test_precision_equal_to_tau_is_accepted` (tau = 1) |
| P25 | GPE-IT takes the least informative literal | `TestPruningBoundaries::test_information_theoretic_picks_the_most_informative_literal` |
| P26 | GPE-IT stops at precision > tau instead of >= tau | `TestPruningBoundaries::test_information_theoretic_stops_at_precision_equal_to_tau` |

On random data these cases never occur: ties and exact equality with tau need constructed values.

## Survivor

| Mutant | What it changes | Why it survives |
|---|---|---|
| P33 | certified search accepts a subset only if `lower > tau` instead of `lower >= tau` | Equivalent in practice. The bound is a quantile of a continuous distribution; it equals tau exactly only by coincidence, and for tau = 1 no bound reaches 1 (a bound of 1 would need alpha = 1). The edge tests, which call this package, do not notice it either (`--with-edge`). |

## Limits

Some of the 34 mutants are close relatives (P22 and P23 are both comparisons in the pruning loop; P17 and
P18 both change the routing of NaN), so 33 of 34 overstates the independence of the evidence. A mutant that
changes a descriptive field only (P08, the certificate's `family_size`) is detected only because a test
now reads that field.
