# Mutation check of the C port

`run_mutation.py` applies 29 small, one-place changes ("mutants") to copies of `edge/c`, builds the
host tests against each copy and records whether they notice. `edge/c` is never modified: the copy is
passed to `tests/test_edge_ports.py` through the environment variable `GPE_EDGE_C_DIR` (unset, the tests
use `edge/c` as before). A mutant counts as detected when at least one test fails or errors. A mutant
that does not compile under the test flags (`-std=c99 -Wall -Wextra -pedantic -Werror`) is reported as
`invalid`, not as detected. Before the mutants, the unmodified copy must pass.

    .venv/bin/python edge/mutation/run_mutation.py              # all mutants, rewrites results.csv, about 10 minutes
    .venv/bin/python edge/mutation/run_mutation.py M05 M11      # some of them
    .venv/bin/python edge/mutation/run_mutation.py --sanitize   # a second pass with sanitizer flags

`results.csv` has one row per mutant: id, file, description, `detected`, number of failing or erroring
tests (parametrised cases count separately), and the test functions that failed. The mutants are
listed in `MUTANTS` in the script, each as the exact text replaced and its replacement.

They cover the split test and NaN direction, the path literals, simplification, the compiled mask and
leaf lookup, the online precision test (`need[]`, cross-multiplication, ties), the rule hash, TreeSHAP
(EXTEND, leaf sign, cover fractions, workspace size) and the abductive explanation (bit index, stack,
order of features, sufficiency test).

## Result

25 of 29 detected, 4 survived. The count is of this script on this machine, not a statement about
all possible bugs.

| Mutant | What it changes | Why it survives |
|---|---|---|
| M03 | `gpe_tree_low_bits(n)` for n >= 32 returns 0x7FFFFFFF | Needs 32 distinct features on one path, a tree of depth 32. The deepest tree tested has depth 14. A real gap in coverage, narrow: the function is only reached with n < 32 in any test. |
| M15 | removes the explicit `n == 0` test in the online pruning | Equivalent. `need[0] = 1` and `c = 0` when `n = 0`, so the next test `c < need[0]` rejects the literal anyway (`test_need_table_equals_the_float64_mean_comparison` pins `need[0] == 1`). The guard is defensive, not required. |
| M23 | `GPE_SHAP_WS_ELEMS(D)` from (D+2)(D+3)/2 to (D+1)(D+2)/2 | Equivalent by counting: the walk at depth d keeps d+1 elements in its slice, so a leaf at depth D ends at offset (D+1)(D+2)/2. The macro has D+2 elements (16 bytes each) of slack. The mutant is still correct; the slack could be cut. Not changed here. |
| M27 | AXp walk stack `GPE_MAX_DEPTH + 2` entries becomes `GPE_MAX_DEPTH - 2` | A real gap. The walk needs depth + 1 entries. With the default limit of 32 the smaller stack still fits every tested tree; with `-DGPE_MAX_DEPTH=16` and the depth-14 tree it overruns by one entry, which is undefined behaviour that no test can see without a memory checker. |

M18 (the high byte of the feature index in the rule hash) also survived the first run: every model in
the tests had fewer than 16 features, so the high byte was always 0. `TestWideFeatureIndex` in
`tests/test_edge_ports.py` was added for it (a tree on 300 features that splits on features 130 and 270,
hash and literals compared with Python) and it now fails M18. The results file is from the run with
that test.

M27 is the only survivor that a test could catch and that is not equivalent, and it needs
AddressSanitizer or Valgrind. `--sanitize` runs the whole table with
`-fsanitize=address,undefined` (`SANITIZE` in the script). On the machine used here the AddressSanitizer
runtime did not start (the harness hung in its shadow-memory initialisation on macOS), so
`results.csv` has no sanitized columns and M27 stays open. On a Linux machine `--sanitize` should answer it.

## Limits

The mutants are chosen by hand from the code and are not a random sample, so 25 of 29 is not an
estimate of the share of bugs the tests find. Each mutant is a single textual change; combinations are
not tried. The firmware on the boards is not built here (see `edge/README.md`).
