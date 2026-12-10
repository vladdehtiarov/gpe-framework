"""
Differential tests of the C ports in edge/ against the Python package.

The C library is compiled with the host compiler and run on instances exported to
a file. Compared against Python:
  GPE-compiled   rule of every instance, against CompiledExplanations
  GPE-online     rule of every instance, against GPEExplainer on the same background
  TreeSHAP       against shap.TreeExplainer(feature_perturbation='tree_path_dependent')
  path AXp       against edge.reference, and against a brute-force check of
                 sufficiency and minimality on a tree small enough to enumerate
Instances include NaN, +-inf and float32 values on and next to every threshold.
The tests are skipped when no C compiler is found. No part of this file measures
a device; the firmware itself is not built here.

Author: Vladyslav Dehtiarov
"""

import itertools
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from sklearn.datasets import make_classification
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from edge import collect, reference  # noqa: E402
from edge.export_c import export_header, need_table  # noqa: E402
from gpe import GPEExplainer, compile_explanations  # noqa: E402

EDGE = ROOT / "edge"
# The sources under test. GPE_EDGE_C_DIR points the tests at another copy of edge/c, which is how
# edge/mutation/run_mutation.py runs them against broken versions; unset, it is edge/c.
C_DIR = Path(os.environ.get("GPE_EDGE_C_DIR") or EDGE / "c")


def _find_compiler():
    for name in (os.environ.get("CC"), "clang", "gcc", "cc"):
        if name and shutil.which(name):
            return shutil.which(name)
    return None


CC = _find_compiler()
pytestmark = [
    pytest.mark.skipif(CC is None, reason="no C compiler on this machine"),
    # scikit-learn sums X with NaN while checking it
    pytest.mark.filterwarnings("ignore:invalid value encountered in reduce:RuntimeWarning"),
]

# GPE_EDGE_EXTRA_CFLAGS adds compiler flags, for example -fsanitize=address,undefined
CFLAGS = ["-std=c99", "-O2", "-Wall", "-Wextra", "-pedantic", "-Werror",
          *shlex.split(os.environ.get("GPE_EDGE_EXTRA_CFLAGS", ""))]
LIB = [str(C_DIR / name) for name in ("gpe_core.c", "gpe_shap.c", "gpe_axp.c")]


def compile_c(sources, header_dir, out, extra=()):
    cmd = [CC, *CFLAGS, f"-I{C_DIR}", f"-I{header_dir}", f"-I{EDGE / 'firmware' / 'common'}",
           '-DGPE_MODEL_HEADER="gpe_model.h"', *extra, *sources, "-o", str(out)]
    done = subprocess.run(cmd, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    return out


class Runner:
    """A harness binary for one exported model."""

    def __init__(self, directory: Path):
        self.dir = directory
        self.exe = compile_c([str(EDGE / "host" / "harness.c"), *LIB], directory, directory / "harness")

    def run(self, method: str, X: np.ndarray):
        path = self.dir / "instances.f32"
        np.ascontiguousarray(X, dtype="<f4").tofile(path)
        done = subprocess.run([str(self.exe), method, str(path)], capture_output=True, text=True)
        assert done.returncode == 0, done.stdout[-300:] + done.stderr
        return done.stdout.splitlines()

    def rules(self, method: str, X: np.ndarray):
        """Parsed rules: (class index, hash, sorted literal tuples)."""
        out = []
        for line in self.run(method, X):
            head, *lits = line.split()
            pred, n, digest = head, lits[0], lits[1]
            lits = lits[2:]
            assert int(n) == len(lits)
            parsed = []
            for lit in lits:
                f, gt, miss, bits, _ = lit.split(",")
                parsed.append((int(f), int(gt), int(miss), int(bits, 16)))
            out.append((int(pred), int(digest, 16), parsed))
        return out

    def sizes(self):
        done = subprocess.run([str(self.exe), "sizes"], capture_output=True, text=True, check=True)
        return {k: int(v) for k, v in (line.split() for line in done.stdout.splitlines())}


def boundary_instances(model, base: np.ndarray, rng, count: int) -> np.ndarray:
    """Rows that put one feature on a threshold, next to it, or at NaN (scikit-learn rejects infinity)."""
    tree_ = model.tree_
    nodes = np.flatnonzero(tree_.children_left != tree_.children_right)
    rows = []
    for _ in range(count):
        node = int(rng.choice(nodes))
        row = base[rng.randint(len(base))].astype(np.float32).copy()
        f = int(tree_.feature[node])
        t64 = float(tree_.threshold[node])
        t32 = reference.round_down_f32(t64)
        row[f] = [
            t32, np.nextafter(t32, np.float32(np.inf)), np.nextafter(t32, np.float32(-np.inf)),
            np.float32(t64), np.nan,
        ][rng.randint(5)]
        if np.isinf(row[f]):  # a split that only separates NaN has threshold inf
            row[f] = np.sign(row[f]) * np.finfo(np.float32).max
        rows.append(row)
    return np.array(rows, dtype=np.float32)


def make_data(kind: str):
    rng = np.random.RandomState(1)
    if kind == "multiclass":
        X, y = make_classification(n_samples=9000, n_features=10, n_informative=6, n_classes=3,
                                   n_clusters_per_class=1, flip_y=0.03, random_state=3)
    else:
        X, y = make_classification(n_samples=9000, n_features=12, n_informative=6, flip_y=0.03, random_state=2)
    X = X.astype(np.float32).astype(np.float64)
    if kind == "nan":
        X[rng.rand(*X.shape) < 0.12] = np.nan
    return X, y


SCENARIOS = {
    # name: (data kind, depth, tau, simplify)
    "plain": ("plain", 7, 0.95, True),
    "nan": ("nan", 6, 0.90, True),
    "unsimplified": ("plain", 5, 0.99, False),
    "multiclass": ("multiclass", 6, 0.95, True),
}


class Scenario:
    def __init__(self, name: str, directory: Path):
        kind, depth, tau, simplify = SCENARIOS[name]
        X, y = make_data(kind)
        self.tau, self.simplify = tau, simplify
        self.X_train, self.y_train = X[:6000], y[:6000]
        self.model = DecisionTreeClassifier(max_depth=depth, random_state=0).fit(self.X_train, self.y_train)
        self.background = self.X_train[:300]
        self.explainer = GPEExplainer(self.model, X_train=self.background, min_precision=tau, simplify=simplify)
        self.compiled = compile_explanations(self.explainer)
        rng = np.random.RandomState(7)
        test = X[6000:8000]
        self.X = np.vstack([test, boundary_instances(self.model, test, rng, 1500)]).astype(np.float32)
        self.X_test_embedded = self.X[:40]
        self.export = export_header(
            self.model, X_background=self.background, compiled=self.compiled, min_precision=tau,
            simplify=simplify, X_test=self.X_test_embedded)
        directory.mkdir(parents=True, exist_ok=True)
        self.export.write(directory / "gpe_model.h")
        self.dir = directory
        self.runner = Runner(directory)
        self.leaf_class = np.argmax(self.model.tree_.value[:, 0, :], axis=1)

    def class_index(self, X):
        return self.leaf_class[self.model.apply(X.astype(np.float32))]

    def instances_covering_leaves(self, limit: int) -> np.ndarray:
        """Indices that reach every leaf at least once, then fill up to `limit`."""
        leaves = self.model.apply(self.X)
        first = {int(leaf): i for i, leaf in reversed(list(enumerate(leaves)))}
        chosen = sorted(set(first.values()))
        rest = [i for i in range(len(self.X)) if i not in set(chosen)]
        return np.array(chosen + rest[: max(0, limit - len(chosen))])


@pytest.fixture(scope="module", params=list(SCENARIOS))
def scenario(request, tmp_path_factory):
    return Scenario(request.param, tmp_path_factory.mktemp(request.param))


class TestHelpers:
    def test_round_down_f32_never_exceeds_and_is_tight(self):
        rng = np.random.RandomState(0)
        values = np.concatenate([rng.randn(2000), rng.randn(500) * 1e30, rng.randn(500) * 1e-30,
                                 np.float32(rng.randn(500)).astype(np.float64)])
        for v in values:
            r = reference.round_down_f32(float(v))
            assert float(r) <= v
            assert float(np.nextafter(r, np.float32(np.inf))) > v

    @pytest.mark.parametrize("tau", [0.5, 0.7, 0.9, 0.95, 0.99, 0.999, 1.0])
    def test_need_table_equals_the_float64_mean_comparison(self, tau):
        """c / m >= tau in float64 for every pair, as GPEExplainer evaluates it."""
        n = 250
        need = need_table(n, tau)
        for m in range(1, n + 1):
            for c in range(m + 1):
                mean = float((np.arange(m) < c).mean())  # the mean of a boolean array, as in the package
                assert (c >= need[m]) == (mean >= tau), (m, c, tau)
        assert need[0] == 1


class TestDifferential:
    def test_predict_matches_sklearn(self, scenario):
        got = [int(line) for line in scenario.runner.run("predict", scenario.X)]
        assert got == list(scenario.class_index(scenario.X))
        pred = scenario.model.predict(scenario.X.astype(np.float64))
        assert np.array_equal(scenario.model.classes_[got], pred)

    def test_compiled_rules_identical_to_python(self, scenario):
        rules = scenario.runner.rules("compiled", scenario.X)
        assert len(rules) == len(scenario.X) >= 3500
        classes = scenario.class_index(scenario.X)
        for x, p, (pred, digest, lits) in zip(scenario.X, classes, rules):
            expected = scenario.compiled.explain(x.astype(np.float64)).rule.conditions
            expected_lits = sorted(reference.condition_literal(c) for c in expected)
            assert pred == p
            assert sorted(lits) == expected_lits
            assert digest == reference.conditions_signature(int(p), expected)

    def test_online_rules_identical_to_python(self, scenario):
        """GPEExplainer.explain on the background, with its own tie-breaking, for 1200 instances."""
        chosen = scenario.instances_covering_leaves(1200)
        X = scenario.X[chosen]
        rules = scenario.runner.rules("online", X)
        classes = scenario.class_index(X)
        for x, p, (pred, digest, lits) in zip(X, classes, rules):
            expected = scenario.explainer.explain(x.astype(np.float64)).rule.conditions
            assert pred == p
            assert sorted(lits) == sorted(reference.condition_literal(c) for c in expected)
            assert digest == reference.conditions_signature(int(p), expected)

    def test_online_equals_compiled_on_every_instance(self, scenario):
        """The rule of x depends only on its leaf, so the two C methods must agree everywhere."""
        online = scenario.runner.rules("online", scenario.X)
        compiled = scenario.runner.rules("compiled", scenario.X)
        assert online == compiled

    def test_axp_matches_reference(self, scenario):
        rules = scenario.runner.rules("axp", scenario.X[:1500])
        for x, (pred, digest, lits) in zip(scenario.X, rules):
            p, kept, _ = reference.axp_reference(scenario.model, x.astype(np.float64), scenario.simplify)
            assert pred == p
            assert sorted(lits) == sorted(reference.condition_literal(c) for c in kept)
            assert digest == reference.conditions_signature(p, kept)

    def test_sizes_match_the_c_arrays(self, scenario):
        c_sizes = scenario.runner.sizes()
        assert c_sizes
        for name, size in c_sizes.items():
            assert scenario.export.sizes[name] == size, name
        assert scenario.export.bytes_for("compiled") == (
            scenario.export.bytes_for("predict") + c_sizes["gpe_leaf_masks"])
        assert c_sizes["gpe_leaf_masks"] == scenario.compiled.storage_bytes()

    def test_the_embedded_test_vectors_pass_on_the_host_build_of_the_firmware(self, scenario, tmp_path):
        """firmware/common/bench.c, with host hooks: every method reproduces the stored reference."""
        pytest.importorskip("shap")  # the stored reference of the shap method comes from it
        exe = compile_c([str(EDGE / "host" / "bench_host.c"), str(EDGE / "firmware" / "common" / "bench.c"), *LIB],
                        scenario.dir, tmp_path / "bench")
        out = subprocess.run([str(exe)], capture_output=True, text=True, check=True).stdout.splitlines()
        rows = [line.split(",") for line in out if line.startswith("R,")]
        n_inst = len(scenario.X_test_embedded)
        methods = {"nop", "predict", "compiled", "online", "shap", "axp"}
        assert {r[2] for r in rows} == methods
        assert len(rows) == len(methods) * n_inst * 3
        for r in rows:
            if r[2] != "nop":
                assert r[6] == "1", r
            assert int(r[5]) >= 0
        assert sum(line.startswith("S,") for line in out) == len(methods)
        assert out[0].startswith("# begin run=0") and out[-1] == "# end run=0"


class TestTreeShap:
    @pytest.mark.parametrize("name", ["plain", "multiclass"])
    def test_equals_shap_tree_path_dependent(self, name, tmp_path_factory):
        shap = pytest.importorskip("shap")
        sc = Scenario(name, tmp_path_factory.mktemp("shap_" + name))
        # 1000 test rows and 1000 boundary rows; every value is float32, so shap and sklearn agree
        X = np.vstack([sc.X[:1000], sc.X[2000:3000]])
        d, c = sc.model.n_features_in_, len(sc.model.classes_)
        lines = sc.runner.run("shap", X)
        got = np.array([[float(v) for v in line.split()] for line in lines])
        phi = got[:, : d * c].reshape(len(X), d, c)
        bias = got[:, d * c:]

        # Boundary rows hold NaN; shap in float64 sends NaN the sklearn way only for trees fitted
        # without missing values, so these are compared on rows without NaN.
        finite = np.isfinite(X).all(axis=1)
        explainer = shap.TreeExplainer(sc.model, feature_perturbation="tree_path_dependent")
        ref = np.asarray(explainer.shap_values(X[finite].astype(np.float64)))
        if ref.ndim == 2:
            ref = ref[:, :, None]
        assert ref.shape == phi[finite].shape
        assert np.abs(ref - phi[finite]).max() < 1e-5
        assert finite.sum() >= 1500
        assert np.isnan(X).any(axis=1).sum() > 100  # the NaN rows are covered by the additivity check below

        # Additivity on every row: bias + sum of attributions = the tree's probability of each class.
        proba = sc.model.predict_proba(X.astype(np.float64))
        assert np.abs(bias + phi.sum(axis=1) - proba).max() < 1e-5
        expected = np.atleast_1d(explainer.expected_value)
        assert np.abs(bias[0] - expected).max() < 1e-5

    def test_nan_rows_follow_the_learned_direction(self, tmp_path_factory):
        """With NaN in the training data, additivity still holds and NaN rows are handled."""
        shap = pytest.importorskip("shap")
        sc = Scenario("nan", tmp_path_factory.mktemp("shap_nan"))
        X = np.vstack([sc.X[:1000], sc.X[2000:3000]])
        d, c = sc.model.n_features_in_, 2
        got = np.array([[float(v) for v in line.split()] for line in sc.runner.run("shap", X)])
        phi = got[:, : d * c].reshape(len(X), d, c)
        bias = got[:, d * c:]
        proba = sc.model.predict_proba(X.astype(np.float64))
        assert np.isnan(X).any(axis=1).sum() > 500
        assert np.abs(bias + phi.sum(axis=1) - proba).max() < 1e-5
        # shap's own handling of NaN is compared where it exists
        explainer = shap.TreeExplainer(sc.model, feature_perturbation="tree_path_dependent")
        finite = np.isfinite(X).all(axis=1)
        ref = np.asarray(explainer.shap_values(X[finite].astype(np.float64)))
        assert finite.sum() >= 100
        assert np.abs(ref - phi[finite]).max() < 1e-5


def reps_for(model, f: int, n_cells_extra: bool = True):
    """One value per cell of feature f's thresholds, and NaN: tree output depends on nothing finer."""
    t = sorted({float(reference.round_down_f32(float(v)))
                for v, g in zip(model.tree_.threshold, model.tree_.feature) if g == f})
    vals = [np.float32(v) for v in t] + [np.nextafter(np.float32(t[-1]), np.float32(np.inf))]
    return vals + [np.float32(np.nan)]


class TestAxpBruteForce:
    def test_sufficient_and_subset_minimal_on_a_small_tree(self, tmp_path):
        rng = np.random.RandomState(5)
        X = rng.randint(0, 6, size=(900, 5)).astype(np.float64)
        X[rng.rand(*X.shape) < 0.08] = np.nan
        y = ((np.nan_to_num(X[:, 0], nan=2) > 2) & (np.nan_to_num(X[:, 1], nan=3) < 4)
             | (np.nan_to_num(X[:, 2], nan=1) > 3) | (X[:, 3] == 1)).astype(int)
        model = DecisionTreeClassifier(max_depth=4, random_state=0).fit(X, y)
        used = sorted(set(int(f) for f in model.tree_.feature if f >= 0))
        cells = {f: reps_for(model, f) for f in used}
        assert len(used) >= 3

        directory = tmp_path / "axp"
        directory.mkdir()
        export_header(model, X_background=X, min_precision=0.95).write(directory / "gpe_model.h")
        runner = Runner(directory)

        # Instances: training rows, every cell pair of two features, and random cells of all used features
        rows = [r.astype(np.float32) for r in X[:250]]
        base = np.zeros(5, dtype=np.float32)
        for a, b in itertools.product(cells[used[0]], cells[used[1]]):
            row = base.copy()
            row[used[0]], row[used[1]] = a, b
            rows.append(row)
        for _ in range(400):  # random cell of every used feature
            row = base.copy()
            for f in used:
                row[f] = cells[f][rng.randint(len(cells[f]))]
            rows.append(row)
        rows = np.array(rows, dtype=np.float32)

        checked, sizes = 0, set()
        for x, (pred, _, lits) in zip(rows, runner.rules("axp", rows)):
            assert pred == int(model.predict(x.reshape(1, -1).astype(np.float64))[0])
            kept = {lit[0] for lit in lits}

            def forced(feature_set):
                """All assignments of the features outside the set give the class of x."""
                free = [f for f in used if f not in feature_set]
                grid = np.tile(x, (int(np.prod([len(cells[f]) for f in free])) or 1, 1))
                for i, combo in enumerate(itertools.product(*[cells[f] for f in free])):
                    for f, v in zip(free, combo):
                        grid[i, f] = v
                return bool((model.predict(grid.astype(np.float64)) == pred).all())

            assert forced(kept), "the set does not force the class"
            for f in kept:
                assert not forced(kept - {f}), f"feature {f} could be dropped"
            sizes.add(len(kept))
            checked += 1
        assert checked == len(rows) > 600
        assert len(sizes) > 1  # explanations of more than one size were exercised


class TestInfinity:
    def test_infinite_inputs_take_the_branch_of_the_largest_floats(self, tmp_path):
        """scikit-learn rejects inf, so the C tree is checked against the extreme finite floats."""
        sc = Scenario("plain", tmp_path)
        rng = np.random.RandomState(0)
        big = np.float32(np.finfo(np.float32).max)
        X = sc.X[:300].copy()
        mask = rng.rand(*X.shape) < 0.3
        inf_rows = np.where(mask, np.where(rng.rand(*X.shape) < 0.5, np.inf, -np.inf), X).astype(np.float32)
        finite_rows = np.where(np.isinf(inf_rows), np.sign(inf_rows) * big, inf_rows).astype(np.float32)
        got = [int(v) for v in sc.runner.run("predict", inf_rows)]
        assert got == list(sc.class_index(finite_rows))
        assert sc.runner.rules("compiled", inf_rows) == sc.runner.rules("compiled", finite_rows)


class TestWideFeatureIndex:
    def test_feature_indices_above_255_reach_the_rule_hash_and_the_literals(self, tmp_path):
        """Both bytes of a 16-bit feature index enter the hash; the other models have under 16 features."""
        rng = np.random.RandomState(8)
        X = rng.randn(4000, 300).astype(np.float32).astype(np.float64)
        y = ((X[:, 130] > 0) & (X[:, 270] > -0.3)) | (X[:, 40] > 1.2)
        model = DecisionTreeClassifier(max_depth=5, random_state=0).fit(X, y.astype(int))
        used = {int(f) for f in model.tree_.feature if f >= 0}
        assert {130, 270} <= used
        explainer = GPEExplainer(model, X_train=X[:300], min_precision=0.95)
        compiled = compile_explanations(explainer)
        export_header(model, X_background=X[:300], compiled=compiled, min_precision=0.95).write(tmp_path / "gpe_model.h")
        runner = Runner(tmp_path)
        Xt = X[:300].astype(np.float32)
        classes = np.argmax(model.tree_.value[:, 0, :], axis=1)[model.apply(Xt)]
        for method in ("compiled", "axp"):
            for got, x, p in zip(runner.rules(method, Xt), Xt, classes):
                if method == "compiled":
                    kept = compiled.explain(x.astype(np.float64)).rule.conditions
                else:
                    _, kept, _ = reference.axp_reference(model, x.astype(np.float64))
                assert got[1] == reference.conditions_signature(int(p), kept)
                assert sorted(got[2]) == sorted(reference.condition_literal(c) for c in kept)
        assert any(f > 255 for _, _, lits in runner.rules("compiled", Xt) for f, *_ in lits)


class TestHostTimingIsLabelled:
    def test_timing_mode_reports_host_nanoseconds(self, scenario):
        path = scenario.dir / "few.f32"
        scenario.X[:20].astype("<f4").tofile(path)
        out = subprocess.run([str(scenario.runner.exe), "time:compiled", str(path), "5"],
                             capture_output=True, text=True, check=True).stdout
        assert out.startswith("HOST_NS compiled median=") and "calls=100" in out


class TestDeepTree:
    def test_depth_14_with_the_firmware_depth_limit_of_16(self, tmp_path):
        X, y = make_classification(n_samples=12000, n_features=14, n_informative=9, flip_y=0.05, random_state=11)
        X = X.astype(np.float32).astype(np.float64)
        model = DecisionTreeClassifier(max_depth=14, min_samples_leaf=3, random_state=0).fit(X[:8000], y[:8000])
        assert model.get_depth() >= 12
        explainer = GPEExplainer(model, X_train=X[:300], min_precision=0.95)
        compiled = compile_explanations(explainer)
        export_header(model, X_background=X[:300], compiled=compiled).write(tmp_path / "gpe_model.h")
        exe = compile_c([str(EDGE / "host" / "harness.c"), *LIB], tmp_path, tmp_path / "harness",
                        extra=["-DGPE_MAX_DEPTH=16"])
        runner = Runner.__new__(Runner)
        runner.dir, runner.exe = tmp_path, exe
        Xt = X[8000:8600].astype(np.float32)
        classes = np.argmax(model.tree_.value[:, 0, :], axis=1)[model.apply(Xt)]
        for got, x, p in zip(runner.rules("compiled", Xt), Xt, classes):
            expected = compiled.explain(x.astype(np.float64)).rule.conditions
            assert got[1] == reference.conditions_signature(int(p), expected)
        for got, x, p in zip(runner.rules("axp", Xt[:300]), Xt, classes):
            _, kept, _ = reference.axp_reference(model, x.astype(np.float64))
            assert got[1] == reference.conditions_signature(int(p), kept)
        for got, x, p in zip(runner.rules("online", Xt[:150]), Xt, classes):
            expected = explainer.explain(x.astype(np.float64)).rule.conditions
            assert got[1] == reference.conditions_signature(int(p), expected)

    def test_chain_of_depth_32_with_32_distinct_features_at_the_default_limit(self, tmp_path):
        """Row j of class 0 is all ones except feature j; the last row is all ones, class 1. Each feature
        peels exactly one row, so the tree is a chain of 32 splits whatever order scikit-learn picks, and the
        class-0 row at its end has 32 different features on its path (the sets are kept in 32-bit masks).
        Only the last feature matters for that row, so the abductive walk leaves 31 features free and keeps
        a leaf for each on its stack at once: depth + 1 = 33 entries, more than GPE_MAX_DEPTH - 2."""
        d = 32
        X = np.vstack([1.0 - np.eye(d), np.ones((1, d))])
        y = np.r_[np.zeros(d, dtype=int), 1]
        model = DecisionTreeClassifier(random_state=0).fit(X, y)
        assert model.get_depth() == d
        depth_of = np.asarray(model.decision_path(X.astype(np.float32)).sum(axis=1)).ravel() - 1
        deep = int(np.argmax(depth_of))
        assert depth_of[deep] == d and deep < d and y[deep] == 0
        path = model.decision_path(X[deep:deep + 1].astype(np.float32)).indices
        assert len({int(model.tree_.feature[n]) for n in path if model.tree_.feature[n] >= 0}) == d

        rng = np.random.RandomState(4)
        background = np.vstack([X, (rng.rand(300, d) < 0.8).astype(np.float64)])
        explainer = GPEExplainer(model, X_train=background, min_precision=0.95)
        compiled = compile_explanations(explainer)
        export_header(model, X_background=background, compiled=compiled, min_precision=0.95).write(tmp_path / "gpe_model.h")
        runner = Runner(tmp_path)  # the default GPE_MAX_DEPTH, 32
        rows = np.vstack([X, background[len(X):len(X) + 30]]).astype(np.float32)
        classes = model.predict(rows.astype(np.float64))
        for method in ("compiled", "online", "axp"):
            for got, x, p in zip(runner.rules(method, rows), rows, classes):
                if method == "compiled":
                    kept = compiled.explain(x.astype(np.float64)).rule.conditions
                elif method == "online":
                    kept = explainer.explain(x.astype(np.float64)).rule.conditions
                else:
                    _, kept, _ = reference.axp_reference(model, x.astype(np.float64))
                assert got[0] == p
                assert sorted(got[2]) == sorted(reference.condition_literal(c) for c in kept)
                assert got[1] == reference.conditions_signature(int(p), kept)
        # the last feature on the path is the one that separates the row from the class-1 row
        assert [lit[0] for lit in runner.rules("axp", rows[deep:deep + 1])[0][2]] == [deep]

    def test_a_tree_deeper_than_the_build_limit_is_refused_at_compile_time(self, tmp_path):
        X, y = make_classification(n_samples=6000, n_features=10, n_informative=8, flip_y=0.1, random_state=4)
        model = DecisionTreeClassifier(max_depth=20, random_state=0).fit(X, y)
        assert model.get_depth() > 16
        export_header(model).write(tmp_path / "gpe_model.h")
        cmd = [CC, "-std=c99", "-DGPE_MAX_DEPTH=16", f"-I{C_DIR}", f"-I{tmp_path}",
               '-DGPE_MODEL_HEADER="gpe_model.h"', str(EDGE / "host" / "harness.c"), *LIB, "-o", str(tmp_path / "x")]
        done = subprocess.run(cmd, capture_output=True, text=True)
        assert done.returncode != 0 and "GPE_MAX_DEPTH" in done.stderr


class TestCollect:
    def test_parser_keeps_only_complete_runs(self):
        lines = [
            "ets Jul 29 boot garbage", "R,0,predict,0,0,10,1,0",  # before any begin
            "# begin run=3 board=b", "R,3,predict,0,0,10,1,0",  # cut off: no end, next begin follows
            "# begin run=4 board=b counter_hz=100", "R,4,predict,0,0,11,1,0", "R,4,predict,0,1,x,1,0",
            "R,4,bogus,0,0,1,1,0", "R,4,axp,0,0,5,0,2", "S,4,axp,120", "T,4,axp,50,1",
            "# end run=4",
            "# begin run=5 board=b", "R,5,predict,0,0,1,1,0", "# end run=6",
        ]
        runs = list(collect.parse_runs(lines))
        assert [r.number for r in runs] == [4]
        assert runs[0].calls == [("predict", 0, 0, 11, 1, 0), ("axp", 0, 0, 5, 0, 2)]
        assert runs[0].stack == {"axp": 120} and runs[0].wall == {"axp": (50, 1)}

    def test_nm_attribution(self):
        nm = "\n".join([
            "08000000 00000040 T gpe_tree_predict", "08000040 00000100 T gpe_tree_path",
            "08000140 00000080 t gpe_tree_simplify_side.part.0", "080001c0 00000090 T gpe_tree_simplify",
            "08000250 00000200 T gpe_compiled_explain", "08000450 00000300 T gpe_online_explain",
            "08000750 00000060 t gpe_online_holds", "080007b0 00000500 T gpe_shap_explain",
            "08000cb0 00000200 t gpe_shap_walk", "08000eb0 00000150 T gpe_axp_explain",
            "08001000 00000010 T gpe_rule_hash", "08002000 00000100 r gpe_node_feature",
            "08002100 00000200 r gpe_node_threshold", "08002300 00000020 r gpe_leaf_masks",
            "08002320 00000200 r gpe_node_cover", "08002520 00000100 r gpe_leaf_value",
            "08002620 00001000 r gpe_bg_x", "08003620 00000010 r gpe_model", "08003630 00000500 r gpe_test_x",
            "20000000 00000400 b bench_shap_ws", "20000400 00000020 b bench_phi",
            "20000420 00000960 b bench_cycles_buf", "08003700 00000000 T gpe_empty", "not a symbol line",
        ])
        r = collect.attribute_sizes(collect.parse_nm(nm))
        m = r["methods"]
        walk = 0x100 + 0x80 + 0x90
        tree = 0x100 + 0x200 + 0x10
        assert m["predict"]["flash_bytes"] == 0x40 + tree
        assert m["compiled"]["flash_bytes"] == walk + 0x200 + tree + 0x20
        assert m["online"]["flash_bytes"] == walk + 0x300 + 0x60 + tree + 0x1000
        assert m["shap"]["flash_bytes"] == 0x500 + 0x200 + tree + 0x200 + 0x100
        assert m["axp"]["flash_bytes"] == walk + 0x150 + tree
        assert m["shap"]["ram_static_bytes"] == 0x420 and m["axp"]["ram_static_bytes"] == 0
        assert r["excluded"]["test_data_bytes"] == 0x500 and r["excluded"]["bench_ram_bytes"] == 0x960

    def test_capture_and_summary_on_the_host_build(self, tmp_path):
        pytest.importorskip("shap")  # the stored reference of the shap method comes from it
        sc = Scenario("plain", tmp_path / "model")
        exe = compile_c([str(EDGE / "host" / "bench_host.c"), str(EDGE / "firmware" / "common" / "bench.c"), *LIB],
                        sc.dir, tmp_path / "bench")
        log = subprocess.run([str(exe), "3"], capture_output=True, text=True, check=True).stdout
        noisy = "boot junk\n" + log.replace("# end run=2", "# end run=2\ntrailing junk")
        (tmp_path / "serial.log").write_text(noisy)
        rc = collect.main(["capture", "--from-file", str(tmp_path / "serial.log"), "--board", "host",
                           "--runs", "3", "--out-dir", str(tmp_path / "res"), "--git-sha", "deadbeef01"])
        assert rc == 0
        calls = next((tmp_path / "res").glob("*_calls.csv"))
        rows = calls.read_text().splitlines()
        assert rows[0] == ",".join(collect.CALL_FIELDS)
        assert len(rows) - 1 == 3 * 6 * len(sc.X_test_embedded) * 3
        assert all(r.startswith("deadbeef01,host,") for r in rows[1:])
        assert {r.split(",")[2] for r in rows[1:]} == {"0", "1", "2"}
        stem = str(calls)[: -len("_calls.csv")]
        text = collect.summarize([Path(stem)], {})
        assert "Host run on the Mac: a check of the pipeline, not an Edge measurement." in text
        for method in ("predict", "compiled", "online", "shap", "axp"):
            assert f"| {method} |" in text
        assert text.count("| 100.00 |") == 5

    def test_summary_takes_sizes_for_the_board(self, tmp_path):
        stem = tmp_path / "b_sha_t"
        run = collect.Run(0, {"board": "b", "counter": "SysTick", "counter_hz": "125000000", "counter_bits": "24",
                              "instances": "2", "reps": "2", "model_depth": "3", "nodes": "7", "features": "4",
                              "classes": "2", "background": "10", "git": "sha"})
        for method, cycles in (("nop", 10), ("compiled", 110)):
            for i in range(2):
                for r in range(2):
                    run.calls.append((method, i, r, cycles, 1 if method != "nop" else -1, 2))
            run.stack[method] = 200 if method == "nop" else 264
            run.wall[method] = (5, 4)
        collect.write_capture([run], [], stem, "b", "sha")
        sizes = {"b": {"methods": {"compiled": {"flash_bytes": 2048, "ram_static_bytes": 0}}}}
        text = collect.summarize([stem], sizes)
        assert "| compiled | 100 [100-100] | 0.80 | 0.80 | 0.80 | 0.80 | 2.00 | 0 | 64 | 100.00 | 2 |" in text
        assert "Host run" not in text
        # two captures of the same board count as two runs, not as one run twice
        other = tmp_path / "b_sha_t2"
        for suffix in ("_calls.csv", "_runs.csv"):
            shutil.copy(f"{stem}{suffix}", f"{other}{suffix}")
        two = collect.summarize([stem, other], sizes)
        assert ", 2 runs," in two and ", 1 runs," in text
