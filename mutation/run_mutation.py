"""
Mutation check of the Python package gpe/.

Each mutant is one small textual change to a copy of gpe/, of a kind a real bug could make:
a wrong level of the confidence bound, an off-by-one in a union bound, a flipped comparison in
pruning, the wrong direction for a missing value. The library test files are run against every
copy; a mutant is detected when at least one test fails or errors. gpe/ itself is never modified.

The copy sits in a temporary directory together with a copy of tests/, and pytest runs there, so
the mutated package is the one that is imported (the script checks gpe.__file__ before each run).
For the C port see edge/mutation/.

    .venv/bin/python mutation/run_mutation.py              # all mutants, writes mutation/results.csv
    .venv/bin/python mutation/run_mutation.py P01 P21      # selected mutants
    .venv/bin/python mutation/run_mutation.py --jobs 4 --with-edge

Author: Vladyslav Dehtiarov
"""

import argparse
import csv
import os
import re
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TESTS = [
    "test_assumption_counterexamples.py", "test_certified.py", "test_core.py", "test_facts.py",
    "test_metrics.py", "test_robustness.py", "test_tree_utils.py", "test_variants.py",
]
TIMEOUT = 900

# (id, file in gpe/, old text (must occur exactly once), new text, description)
MUTANTS = [
    ("P01", "certified.py", "beta.ppf(alpha, K_arr[valid], n_arr[valid] - K_arr[valid] + 1)",
     "beta.ppf(1 - alpha, K_arr[valid], n_arr[valid] - K_arr[valid] + 1)",
     "Clopper-Pearson lower bound at level 1 - alpha instead of alpha"),
    ("P02", "certified.py", "float(beta.isf(alpha, K + 1, n - K))", "float(beta.ppf(alpha, K + 1, n - K))",
     "Clopper-Pearson upper bound uses the lower tail"),
    ("P03", "certified.py", "math.log((2 ** k - 2) / delta)", "math.log((2 ** k - 1) / delta)",
     "min_coverage: family size 2^k - 1 instead of 2^k - 2"),
    ("P04", "certified.py", "family = family_total if family_total is not None else 2 ** k - 2",
     "family = family_total if family_total is not None else 2 ** k - 1",
     "uniform level split: delta / (2^k - 1) instead of delta / (2^k - 2)"),
    ("P05", "certified.py", "share = budget / n_leaves / (k - 1)", "share = budget / n_leaves / k",
     "layered scheme: budget shared over k sizes instead of the k - 1 proper sizes"),
    ("P06", "certified.py", "_divide(share, math.comb(k, size))", "_divide(share, math.comb(k, size - 1))",
     "layered scheme: wrong number of subsets of the size"),
    ("P07", "certified.py", "return lambda size: budget / n_leaves",
     "return lambda size: budget / n_leaves / (k - 1)",
     "chain scheme: the budget is split over the tests, which fixed-sequence testing does not need"),
    ("P08", "certified.py", "family = 0 if k < 2 else (k - 1 if self.alpha_scheme == 'chain' else 2 ** k - 2)",
     "family = 0 if k < 2 else (k if self.alpha_scheme == 'chain' else 2 ** k - 2)",
     "certificate family size of the chain scheme is k instead of k - 1"),
    ("P09", "compiled.py", "sum(2 ** k - 2 for k in lengths if k >= 2) or None",
     "sum(2 ** k - 2 for k in lengths if k > 2) or None",
     "simultaneous table: family_total leaves out leaves with two literals"),
    ("P10", "compiled.py", "'n_leaves': max(1, sum(k >= 2 for k in lengths))", "'n_leaves': max(1, len(lengths))",
     "simultaneous table: n_leaves counts leaves with fewer than two literals"),
    ("P11", "certified.py", "trivial or (self.interval != 'wilson' and self.alpha_scheme != 'chain')",
     "trivial or (self.interval != 'wilson' or self.alpha_scheme != 'chain')",
     "confidence_bound_valid true when either condition holds instead of both"),
    ("P12", "explanation.py", "self.trivial or (self.guarantee and self.alpha_scheme != 'chain')",
     "self.trivial or self.guarantee",
     "confidence_bound_valid of a stored certificate ignores the chain scheme"),
    ("P13", "certified.py", "guarantee=self.interval != 'wilson',", "guarantee=True,",
     "Wilson interval reported as a guarantee"),
    ("P14", "explanation.py", "rounded = np.nextafter(rounded, np.float32(-np.inf))", "rounded = rounded",
     "rounding a threshold to float32 no longer rounds down"),
    ("P15", "explanation.py", "if float(rounded) > value:", "if float(rounded) >= value:",
     "float32 rounding down also steps below a threshold that is already a float32"),
    ("P16", "explanation.py", "            value = float(np.float32(value))\n            threshold = float(threshold)",
     "            value = float(value)\n            threshold = float(threshold)",
     "single-row evaluation skips the float32 rounding of the feature value"),
    ("P17", "tree_utils.py", "go_left = missing_left is not None and bool(missing_left[node])", "go_left = False",
     "the path walk sends NaN right whatever the split learned"),
    ("P18", "tree_utils.py", "return bool(tree_.missing_go_to_left[node_id]) == went_left",
     "return bool(tree_.missing_go_to_left[node_id]) != went_left",
     "a literal accepts NaN on the branch the tree does not send it to"),
    ("P19", "tree_utils.py", "tightest(lower_bounds, lambda c: (-c.threshold, c.operator != '>'))",
     "tightest(lower_bounds, lambda c: (c.threshold, c.operator != '>'))",
     "merging keeps the loosest lower bound"),
    ("P20", "tree_utils.py", "tightest(upper_bounds, lambda c: (c.threshold, c.operator != '<'))",
     "tightest(upper_bounds, lambda c: (c.threshold, c.operator == '<'))",
     "merging at equal thresholds keeps the non-strict upper bound"),
    ("P21", "tree_utils.py", "missing = all(c.matches_missing for c in sources)",
     "missing = any(c.matches_missing for c in sources)",
     "a merged literal accepts NaN if any source does instead of all"),
    ("P22", "core.py", "if precision >= self.min_precision and precision > best_precision:",
     "if precision >= self.min_precision and precision >= best_precision:",
     "greedy pruning: a tie goes to the later literal"),
    ("P23", "core.py", "if precision >= self.min_precision and precision > best_precision:",
     "if precision > self.min_precision and precision > best_precision:",
     "pruning stops at precision > tau instead of >= tau"),
    ("P24", "core.py", "if mask.sum() == 0:\n            return float('nan')",
     "if mask.sum() == 0:\n            return 1.0",
     "a rule with no rows in its region gets precision 1 instead of NaN"),
    ("P25", "novel_methods.py", "best = remaining.pop(int(np.argmax(scores)))", "best = remaining.pop(int(np.argmin(scores)))",
     "GPE-IT picks the literal with the least mutual information"),
    ("P26", "novel_methods.py", "agrees[mask].mean() >= self.min_precision", "agrees[mask].mean() > self.min_precision",
     "GPE-IT stops at precision > tau instead of >= tau"),
    ("P27", "compiled.py", "per_leaf = math.ceil(depth / 8) + (8 if with_counts else 0)",
     "per_leaf = depth // 8 + (8 if with_counts else 0)",
     "compiled storage: mask width rounded down instead of up"),
    ("P28", "compiled.py", "mask |= 1 << depth", "mask |= 1 << (depth + 1)",
     "compiled mask: bit index of a literal off by one"),
    ("P29", "explanation.py", "return float('nan') if value is None else float(value)",
     "return 0.0 if value is None else float(value)",
     "JSON round trip reads null back as 0 instead of NaN"),
    ("P30", "explanation.py", "return 'Infinity' if value > 0 else '-Infinity'", "return '-Infinity' if value > 0 else 'Infinity'",
     "JSON: the signs of the infinities are swapped"),
    ("P31", "certified.py", "-K_c[passed] / n_c[passed], -n_c[passed]))", "-K_c[passed] / n_c[passed], n_c[passed]))",
     "exact search: ties between certified subsets go to the smaller coverage"),
    ("P32", "certified.py", "key=lambda i: (importance[i], i))", "key=lambda i: (-importance[i], i))",
     "chain order: literals by descending instead of ascending impurity decrease"),
    ("P33", "certified.py", "ok = lower >= self.min_precision", "ok = lower > self.min_precision",
     "certified search: the bound must exceed tau instead of reaching it"),
    ("P34", "tree_utils.py", "if all(literal.matches_missing for literal in literals):",
     "if any(literal.matches_missing for literal in literals):",
     "path reachability: a feature is satisfied by NaN if any literal accepts it"),
]


def apply_mutant(dest: Path, mutant) -> None:
    mid, name, old, new, _ = mutant
    path = dest / "gpe" / name
    text = path.read_text()
    if text.count(old) != 1:
        raise SystemExit(f"{mid}: the text to replace occurs {text.count(old)} times in {name}")
    path.write_text(text.replace(old, new))


def prepare(mutant, scratch: Path) -> Path:
    work = Path(tempfile.mkdtemp(prefix=mutant[0] + "_", dir=scratch))
    shutil.copytree(ROOT / "gpe", work / "gpe", ignore=shutil.ignore_patterns("__pycache__"))
    (work / "tests").mkdir()
    for name in ["__init__.py", "compat.py", "test_edge_ports.py", *TESTS]:
        shutil.copy(ROOT / "tests" / name, work / "tests" / name)
    if mutant[2] is not None:
        apply_mutant(work, mutant)
    return work


def check_import(work: Path) -> str:
    """Empty string when `import gpe` in the work directory gives the copy there and it compiles."""
    env = dict(os.environ, PYTHONPATH=str(work), PYTHONDONTWRITEBYTECODE="1")
    done = subprocess.run([sys.executable, "-c", "import gpe, os; print(os.path.dirname(gpe.__file__))"],
                          cwd=work, env=env, capture_output=True, text=True)
    if done.returncode != 0:
        return "import error: " + (done.stderr.strip().splitlines() or ["?"])[-1]
    if Path(done.stdout.strip()).resolve() != (work / "gpe").resolve():
        raise SystemExit(f"gpe is imported from {done.stdout.strip()}, not from the mutated copy {work / 'gpe'}")
    return ""


def run_tests(work: Path, files=None):
    env = dict(os.environ, PYTHONPATH=str(work), PYTHONDONTWRITEBYTECODE="1")
    cmd = [sys.executable, "-m", "pytest", *[f"tests/{t}" for t in (files or TESTS)], "-q", "-p", "no:cacheprovider",
           "-rfE"]
    try:
        done = subprocess.run(cmd, cwd=work, env=env, capture_output=True, text=True, timeout=TIMEOUT)
    except subprocess.TimeoutExpired:
        return 1, "timeout", "ok"
    out = done.stdout
    last = out.splitlines()[-1] if out else ""
    failed = sum(int(n) for n in re.findall(r"(\d+) failed", last))
    errors = sum(int(n) for n in re.findall(r"(\d+) error", last))
    passed = sum(int(n) for n in re.findall(r"(\d+) passed", last))
    names = sorted({re.sub(r"\[.*", "", m.group(1)).split("::")[-1]
                    for m in re.finditer(r"^(?:FAILED|ERROR) (\S+)", out, re.M)})
    if failed + errors == 0 and (done.returncode != 0 or passed == 0):
        return 0, "", f"pytest exit {done.returncode}: {out[-200:]}"
    return failed + errors, " ".join(names), "ok"


def evaluate(mutant, scratch: Path, with_edge: bool = False):
    work = prepare(mutant, scratch)
    bad = check_import(work)
    if bad:
        return dict(id=mutant[0], status="invalid", note=bad)
    count, names, outcome = run_tests(work)
    if outcome != "ok":
        return dict(id=mutant[0], status="harness-error", note=outcome)
    row = dict(id=mutant[0], status="ok", count=count, names=names, note="")
    if with_edge and not count and mutant[2] is not None:
        # a survivor of the library tests: do the differential tests of the C port, which call this package, notice?
        shutil.copytree(ROOT / "edge", work / "edge", ignore=shutil.ignore_patterns("__pycache__", "results", "mutation"))
        row["edge_count"], row["edge_names"], outcome = run_tests(work, ["test_edge_ports.py"])
        if outcome != "ok":
            row["note"] = outcome
    return row


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ids", nargs="*", help="mutant ids to run (default: all)")
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--out", type=Path, default=HERE / "results.csv")
    ap.add_argument("--with-edge", action="store_true",
                    help="run tests/test_edge_ports.py (needs a C compiler and shap) on the mutants that survive")
    args = ap.parse_args(argv)

    chosen = [m for m in MUTANTS if not args.ids or m[0] in args.ids]
    if not chosen:
        raise SystemExit("no such mutant")
    before = subprocess.run(["git", "status", "--porcelain", "--", "gpe"], cwd=ROOT,
                            capture_output=True, text=True).stdout

    with tempfile.TemporaryDirectory(prefix="gpe_pymutation_") as tmp:
        scratch = Path(tmp)
        base = evaluate(("P00", "", None, None, "unmodified"), scratch)
        if base["status"] != "ok" or base["count"]:
            print("the unmodified package does not pass the tests:", base, file=sys.stderr)
            return 1
        print("baseline passes", flush=True)
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            rows = list(pool.map(lambda m: evaluate(m, scratch, args.with_edge), chosen))

    after = subprocess.run(["git", "status", "--porcelain", "--", "gpe"], cwd=ROOT,
                           capture_output=True, text=True).stdout
    if before != after:
        print("gpe/ was modified during the run", file=sys.stderr)
        return 1

    fields = ["mutant", "file", "description", "detected", "failing_tests", "killed_by"]
    if args.with_edge:
        fields += ["detected_by_edge_tests", "failing_edge_tests"]
    fields.append("note")
    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for m, r in zip(chosen, rows):
            base_row = dict(mutant=m[0], file="gpe/" + m[1], description=m[4])
            if r["status"] == "invalid":
                w.writerow(dict(base_row, detected="invalid", failing_tests=0, note=r["note"]))
            elif r["status"] != "ok":
                w.writerow(dict(base_row, detected="error", note=r["note"]))
            else:
                row = dict(base_row, detected="yes" if r["count"] else "no", failing_tests=r["count"],
                           killed_by=r["names"], note=r["note"])
                if "edge_count" in r:
                    row.update(detected_by_edge_tests="yes" if r["edge_count"] else "no",
                               failing_edge_tests=r["edge_count"])
                w.writerow(row)
    for m, r in zip(chosen, rows):
        print(m[0], r["status"], r.get("count"), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
