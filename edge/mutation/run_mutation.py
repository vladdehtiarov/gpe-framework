"""
Mutation check of the C port in edge/c.

Each mutant is one small textual change to a copy of edge/c, of a kind a real bug could
make. The host tests (tests/test_edge_ports.py) are run against every copy through
GPE_EDGE_C_DIR; a mutant is detected when at least one test fails or errors. edge/c itself
is never modified.

The tests are run with the ordinary test build. With --sanitize each mutant is run a second
time with the flags in SANITIZE added through GPE_EDGE_EXTRA_CFLAGS, because some bugs (a buffer
a few elements short) only show as memory errors; this needs a toolchain whose sanitizer runtime
starts (AddressSanitizer did not start on the machine the committed results.csv was made on, so
that file has no sanitized columns).

    .venv/bin/python edge/mutation/run_mutation.py              # all mutants, writes results.csv
    .venv/bin/python edge/mutation/run_mutation.py M05 M11      # selected mutants
    .venv/bin/python edge/mutation/run_mutation.py --jobs 4 --sanitize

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
ROOT = HERE.parents[1]
C_SRC = ROOT / "edge" / "c"
TEST = "tests/test_edge_ports.py"
SANITIZE = "-fsanitize=address,undefined -fno-sanitize-recover=undefined -fno-omit-frame-pointer"
TIMEOUT = 900

# (id, file, old text (must occur exactly once), new text, description)
MUTANTS = [
    ("M01", "gpe_internal.h", "return v <= m->threshold[node];", "return v < m->threshold[node];",
     "split test v <= thr becomes v < thr (value exactly on the threshold goes the wrong way)"),
    ("M02", "gpe_internal.h", "return (m->flags[node] & GPE_NODE_MISSING_LEFT) != 0;",
     "return (m->flags[node] & GPE_NODE_MISSING_LEFT) == 0;",
     "NaN goes against the learned missing direction"),
    ("M03", "gpe_internal.h", "0xFFFFFFFFu : ((1u << n) - 1u)", "0x7FFFFFFFu : ((1u << n) - 1u)",
     "low-bits mask for n >= 32 features loses the top bit"),
    ("M04", "gpe_core.c", "return m->leaf_class[m->left[node]];", "return m->leaf_class[node];",
     "predict indexes the leaf table by node id instead of leaf row"),
    ("M05", "gpe_core.c", "lit[n].gt = left ? 0 : 1;", "lit[n].gt = left ? 1 : 0;",
     "path literal gets the opposite side (<= instead of >)"),
    ("M06", "gpe_core.c", "== (left != 0)) ? 1 : 0;", "!= (left != 0)) ? 1 : 0;",
     "miss flag of a path literal inverted (does NaN satisfy the branch taken)"),
    ("M07", "gpe_core.c", "(gt ? path[i].thr > path[best].thr : path[i].thr < path[best].thr)",
     "(gt ? path[i].thr < path[best].thr : path[i].thr > path[best].thr)",
     "simplify keeps the loosest bound instead of the tightest"),
    ("M08", "gpe_core.c", "all_miss &= path[i].miss;", "all_miss = path[i].miss;",
     "merged literal takes the miss flag of the last literal instead of the AND of all"),
    ("M09", "gpe_core.c", "if (!((mask >> d) & 1u)) {", "if (!((mask >> (d + 1)) & 1u)) {",
     "off-by-one in the bit index of the compiled literal mask"),
    ("M10", "gpe_core.c", "out->pred = m->leaf_class[row];",
     "out->pred = (uint8_t)(m->n_classes - 1u - m->leaf_class[row]);",
     "compiled lookup returns the mirrored class"),
    ("M11", "gpe_core.c", "uint16_t row = m->left[leaf];", "uint16_t row = leaf;",
     "compiled mask row taken from the node id instead of the leaf row"),
    ("M12", "gpe_core.c", "c < bg->need[n]", "c <= bg->need[n]",
     "online precision test c >= need[n] becomes c > need[n]"),
    ("M13", "gpe_core.c", "(uint32_t)c * best_n > (uint32_t)best_c * n", "(uint32_t)c * best_n < (uint32_t)best_c * n",
     "cross-multiplication sign flipped: the lowest-precision literal is dropped"),
    ("M14", "gpe_core.c", "(uint32_t)c * best_n > (uint32_t)best_c * n", "(uint32_t)c * best_n >= (uint32_t)best_c * n",
     "tie goes to the later literal instead of the earlier one"),
    ("M15", "gpe_core.c", "if (n == 0 || c < bg->need[n]) {", "if (c < bg->need[n]) {",
     "explicit n == 0 guard removed (need[0] = 1 may already cover it)"),
    ("M16", "gpe_core.c", "if (v != v) {\n        return l->miss;", "if (v != v) {\n        return !l->miss;",
     "online rule evaluation: wrong branch for NaN"),
    ("M17", "gpe_core.c", "h = gpe_rule_fnv(h, rule->n);", "",
     "rule hash omits the literal count"),
    ("M18", "gpe_core.c", "(uint8_t)(rule->lit[i].feature >> 8)", "(uint8_t)(rule->lit[i].feature >> 7)",
     "rule hash: wrong shift for the high byte of the feature index"),
    ("M19", "gpe_shap.c", "p[i + 1].w += one * p[i].w * (float)(i + 1) / (float)(ud + 1);",
     "p[i + 1].w += one * p[i].w * (float)i / (float)(ud + 1);",
     "TreeSHAP EXTEND: weight factor (i+1) replaced by i"),
    ("M20", "gpe_shap.c", "(path[i].one - path[i].zero)", "(path[i].zero - path[i].one)",
     "TreeSHAP leaf contribution has the wrong sign"),
    ("M21", "gpe_shap.c", "float hot_zero = m->cover[hot] / m->cover[node];", "float hot_zero = m->cover[hot] / m->cover[0];",
     "TreeSHAP zero fraction divides by the root cover instead of the parent cover"),
    ("M22", "gpe_shap.c", "in_zero * hot_zero, in_one, (int16_t)split);", "hot_zero, in_one, (int16_t)split);",
     "TreeSHAP: the zero-fraction of a repeated feature is lost on the hot branch"),
    ("M23", "gpe_edge.h", "(((depth) + 2) * ((depth) + 3) / 2)", "(((depth) + 1) * ((depth) + 2) / 2)",
     "SHAP workspace macro cut to the exact bound (D+1)(D+2)/2"),
    ("M24", "gpe_edge.h", "(((depth) + 2) * ((depth) + 3) / 2)", "(((depth) + 0) * ((depth) + 1) / 2)",
     "SHAP workspace macro too small by D+1 elements"),
    ("M25", "gpe_shap.c", "if (ws_elems < (size_t)GPE_SHAP_WS_ELEMS(m->max_depth)) {",
     "if (ws_elems <= (size_t)GPE_SHAP_WS_ELEMS(m->max_depth)) {",
     "workspace size check off by one: a workspace of exactly the required size is refused"),
    ("M26", "gpe_axp.c", "return (int)((fixed >> s) & 1u);", "return (int)((fixed >> (s + 1)) & 1u);",
     "AXp: off-by-one in the bit index of the fixed-feature set"),
    ("M27", "gpe_axp.c", "uint16_t stack[GPE_MAX_DEPTH + 2];", "uint16_t stack[GPE_MAX_DEPTH - 2];",
     "AXp walk stack too small (needs depth + 1 entries)"),
    ("M28", "gpe_axp.c", "for (uint8_t s = 0; s < n; s++) {\n        uint32_t trial",
     "for (int s = (int)n - 1; s >= 0; s--) {\n        uint32_t trial",
     "AXp tries features in descending instead of ascending index order"),
    ("M29", "gpe_axp.c", "if (gpe_axp_sufficient(m, x, pred, features, n, trial)) {",
     "if (!gpe_axp_sufficient(m, x, pred, features, n, trial)) {",
     "AXp keeps a feature set that is not sufficient"),
]


def apply_mutant(dest: Path, mutant) -> None:
    _, name, old, new, _ = mutant
    path = dest / name
    text = path.read_text()
    if text.count(old) != 1:
        raise SystemExit(f"{mutant[0]}: the text to replace occurs {text.count(old)} times in {name}")
    path.write_text(text.replace(old, new))


def compiles(directory: Path) -> str:
    """Empty string when every source compiles cleanly under the test flags, else the error."""
    for src in ("gpe_core.c", "gpe_shap.c", "gpe_axp.c"):
        cmd = [os.environ.get("CC") or "cc", "-std=c99", "-O2", "-Wall", "-Wextra", "-pedantic", "-Werror",
               f"-I{directory}", "-c", str(directory / src), "-o", os.devnull]
        done = subprocess.run(cmd, capture_output=True, text=True)
        if done.returncode != 0:
            return done.stderr.strip().splitlines()[0] if done.stderr.strip() else "compile error"
    return ""


def run_tests(directory: Path, work: Path, sanitize: bool):
    """Returns (failing test count, killed-by test names, outcome string)."""
    env = dict(os.environ, GPE_EDGE_C_DIR=str(directory))
    env.pop("GPE_EDGE_EXTRA_CFLAGS", None)
    if sanitize:
        env["GPE_EDGE_EXTRA_CFLAGS"] = SANITIZE
        env["ASAN_OPTIONS"] = "detect_leaks=0"
    cmd = [sys.executable, "-m", "pytest", TEST, "-q", "-p", "no:cacheprovider", "-rfE",
           f"--basetemp={work / ('pt_san' if sanitize else 'pt')}"]
    try:
        done = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, timeout=TIMEOUT)
    except subprocess.TimeoutExpired:
        return 1, "timeout", "timeout"
    out = done.stdout
    failed = sum(int(n) for n in re.findall(r"(\d+) failed", out.splitlines()[-1] if out else ""))
    errors = sum(int(n) for n in re.findall(r"(\d+) error", out.splitlines()[-1] if out else ""))
    names = sorted({re.sub(r"\[.*", "", m.group(1)).split("::")[-1]
                    for m in re.finditer(r"^(?:FAILED|ERROR) (\S+)", out, re.M)})
    if done.returncode not in (0, 1) and failed + errors == 0:
        return 0, "", f"pytest exit {done.returncode}: {out[-200:]}"
    return failed + errors, " ".join(names), "ok"


def evaluate(mutant, sanitize: bool, scratch: Path):
    mid = mutant[0]
    work = Path(tempfile.mkdtemp(prefix=mid + "_", dir=scratch))
    copy = work / "c"
    shutil.copytree(C_SRC, copy)
    if mutant[2] is not None:
        apply_mutant(copy, mutant)
    bad = compiles(copy)
    if bad:
        return dict(id=mid, status="invalid", note=bad)
    row = dict(id=mid, status="ok", note="")
    row["count"], row["names"], outcome = run_tests(copy, work, False)
    if outcome != "ok":
        row["status"], row["note"] = "harness-error", outcome
    if sanitize and row["status"] == "ok":
        row["count_san"], row["names_san"], outcome = run_tests(copy, work, True)
        if outcome != "ok":
            row["status"], row["note"] = "harness-error", outcome
    return row


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ids", nargs="*", help="mutant ids to run (default: all)")
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--sanitize", action="store_true", help="also run every mutant with the sanitizer flags")
    ap.add_argument("--out", type=Path, default=HERE / "results.csv")
    ap.add_argument("--fail-if-missed", action="store_true",
                    help="exit 1 when a selected mutant is not detected (in the sanitized pass with --sanitize)")
    args = ap.parse_args(argv)

    chosen = [m for m in MUTANTS if not args.ids or m[0] in args.ids]
    if not chosen:
        raise SystemExit("no such mutant")
    sanitize = args.sanitize
    before = subprocess.run(["git", "status", "--porcelain", "--", "edge/c"], cwd=ROOT,
                            capture_output=True, text=True).stdout

    with tempfile.TemporaryDirectory(prefix="gpe_mutation_") as tmp:
        scratch = Path(tmp)
        # the unmodified sources must pass in both builds, or the table means nothing
        base = evaluate(("M00", "", None, None, "unmodified"), sanitize, scratch)
        if base["status"] != "ok" or base["count"] or base.get("count_san"):
            print("the unmodified sources do not pass the tests:", base, file=sys.stderr)
            return 1
        print(f"baseline passes ({'plain and sanitized' if sanitize else 'plain'})", flush=True)
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            rows = list(pool.map(lambda m: evaluate(m, sanitize, scratch), chosen))

    after = subprocess.run(["git", "status", "--porcelain", "--", "edge/c"], cwd=ROOT,
                           capture_output=True, text=True).stdout
    if before != after:
        print("edge/c was modified during the run", file=sys.stderr)
        return 1

    fields = ["mutant", "file", "description", "detected", "failing_tests", "killed_by"]
    if sanitize:
        fields += ["detected_sanitized", "failing_tests_sanitized"]
    fields.append("note")
    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for m, r in zip(chosen, rows):
            if r["status"] == "invalid":
                w.writerow(dict(mutant=m[0], file=m[1], description=m[4], detected="invalid",
                                failing_tests=0, note="does not compile: " + r["note"]))
                continue
            if r["status"] != "ok":
                w.writerow(dict(mutant=m[0], file=m[1], description=m[4], detected="error", note=r["note"]))
                continue
            row = dict(mutant=m[0], file=m[1], description=m[4], detected="yes" if r["count"] else "no",
                       failing_tests=r["count"], killed_by=r["names"])
            if sanitize:
                row["detected_sanitized"] = "yes" if r["count_san"] else "no"
                row["failing_tests_sanitized"] = r["count_san"]
            w.writerow(row)
    for m, r in zip(chosen, rows):
        print(m[0], r.get("status"), "plain:", r.get("count"), "san:", r.get("count_san"), flush=True)
    if args.fail_if_missed:
        key = "count_san" if sanitize else "count"
        missed = [m[0] for m, r in zip(chosen, rows) if r["status"] != "ok" or not r.get(key)]
        if missed:
            print("not detected:", " ".join(missed), file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
