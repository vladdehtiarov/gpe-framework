# Mutation check of the C port

`run_mutation.py` applies 29 small, one-place changes ("mutants") to copies of `edge/c`, builds the
host tests against each copy and records whether they notice. `edge/c` is never modified: the copy is
passed to `tests/test_edge_ports.py` through the environment variable `GPE_EDGE_C_DIR` (unset, the tests
use `edge/c` as before). A mutant counts as detected when at least one test fails or errors. A mutant
that does not compile under the test flags (`-std=c99 -Wall -Wextra -pedantic -Werror`) is reported as
`invalid`, not as detected. Before the mutants, the unmodified copy must pass.

    .venv/bin/python edge/mutation/run_mutation.py              # all mutants, plain build, about 10 minutes
    .venv/bin/python edge/mutation/run_mutation.py M05 M11      # some of them
    .venv/bin/python edge/mutation/run_mutation.py --sanitize   # also a second pass with ASan and UBSan

The committed `results.csv` was made with `--sanitize` in a Linux container (Debian, gcc, aarch64; image
with Python 3.12, numpy, scikit-learn, shap and gcc), because AddressSanitizer does not start on the
macOS machine the first run was made on. The columns `detected` and `failing_tests` are the plain build,
`detected_sanitized` and `failing_tests_sanitized` the same tests built with
`-fsanitize=address,undefined -fno-sanitize-recover=undefined` (`SANITIZE` in the script). The CI job
`sanitize` runs the unmodified tests under the sanitizers and the mutants M24 and M27 with
`--fail-if-missed`.

`results.csv` has one row per mutant: id, file, description, `detected`, number of failing or erroring
tests (parametrised cases count separately), and the test functions that failed. The mutants are
listed in `MUTANTS` in the script, each as the exact text replaced and its replacement.

They cover the split test and NaN direction, the path literals, simplification, the compiled mask and
leaf lookup, the online precision test (`need[]`, cross-multiplication, ties), the rule hash, TreeSHAP
(EXTEND, leaf sign, cover fractions, workspace size) and the abductive explanation (bit index, stack,
order of features, sufficiency test).

## Result

29 mutants. With the plain build 25 are detected; with the sanitizers 27. The unmodified sources pass in
both builds, so the sanitizers found no error in the library itself. Two mutants survive both builds. The
count is of this script, not a statement about all possible bugs.

| Mutant | What it changes | Outcome |
|---|---|---|
| M24 | `GPE_SHAP_WS_ELEMS(D)` shortened to D(D+1)/2: the SHAP workspace is D+1 elements too small | plain: not detected on Linux (detected on macOS, where the overrun lands on live data); sanitized: detected. Whether the plain build notices depends on the memory layout. |
| M27 | AXp walk stack of `GPE_MAX_DEPTH - 2` entries instead of `+ 2` | plain: not detected; sanitized: detected, by `test_chain_of_depth_32_with_32_distinct_features_at_the_default_limit`. The walk needs depth + 1 entries; the overrun is undefined behaviour that only a memory checker reports. |
| M15 | removes the explicit `n == 0` test in the online pruning | Survives both builds. Equivalent: `need[0] = 1` and `c = 0` when `n = 0`, so the next test `c < need[0]` rejects the literal anyway (`test_need_table_equals_the_float64_mean_comparison` pins `need[0] == 1`). The guard is defensive, not required. |
| M23 | `GPE_SHAP_WS_ELEMS(D)` cut from (D+2)(D+3)/2 to (D+1)(D+2)/2 | Survives both builds. Equivalent: the walk at depth d keeps d+1 elements in its slice, so a leaf at depth D ends at offset (D+1)(D+2)/2, and the sanitized build reports no overrun with the smaller macro. The macro has D+2 elements (16 bytes each) of slack. Not changed here. |

Two gaps found by the first run were closed by tests added with this table:
- M18 (the high byte of the feature index in the rule hash) survived because every model had under 16
  features. `TestWideFeatureIndex` uses a tree on 300 features.
- M03 (`gpe_tree_low_bits` for n >= 32) survived because the deepest tree had depth 14.
  `test_chain_of_depth_32_with_32_distinct_features_at_the_default_limit` fits a tree of depth 32 with 32
  different features on one path (rows that are all ones except one feature, plus an all-ones row of the
  other class: each feature peels one row, whatever order scikit-learn picks) and compares compiled,
  online and AXp with Python at the default `GPE_MAX_DEPTH`. The same tree makes the AXp walk hold 33
  entries at once, which is what exposes M27 under the sanitizer.

## Limits

The mutants are chosen by hand from the code and are not a random sample, so 25 of 29 is not an
estimate of the share of bugs the tests find. Each mutant is a single textual change; combinations are
not tried. The firmware on the boards is not built here (see `edge/README.md`). The table is for gcc on Linux; the plain-build column of M24 differs on macOS (see above).
