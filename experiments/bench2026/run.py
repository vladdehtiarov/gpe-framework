"""
Run the benchmark: one file per (dataset, model, seed), so a run can resume.

Usage:
    python -m experiments.bench2026.run --workers 12
    python -m experiments.bench2026.run --datasets diabetes wdbc --seeds 0 --models DT-6
Output: experiments/results_bench2026/raw/*.csv.gz and models.csv
"""

import argparse
import json
import os
import platform
import subprocess
import time
import traceback
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pandas as pd

from gpe.explanation import Rule

from .data import (
    CASE_STUDIES,
    DATASETS,
    MODELS,
    Preprocessor,
    load_table,
    lock_datasets,
    model_quality,
    pick_instances,
    split,
)
from .explainers import ForestMethods, Stochastic, TAU, TreeBoxes, TreeMethods

ROOT = Path(__file__).resolve().parent.parent.parent
OUT_DIR = ROOT / "experiments" / "results_bench2026"
RAW_DIR = OUT_DIR / "raw"

MIN_SUPPORT = 30  # Fewer rows in E make held-out precision "undetermined", not 1.0
N_REPEAT_INSTANCES = 10  # Instances for the consistency and continuity checks
N_NEIGHBOURS = 5
N_RERUNS = 5
N_SUFFICIENCY_ROWS = 1000


def wilson(k, n, z=1.959964):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    center = p + z * z / (2 * n)
    radius = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    denominator = 1 + z * z / n
    return float((center - radius) / denominator), float((center + radius) / denominator)


def jaccard(a, b):
    a, b = set(a), set(b)
    return 1.0 if not a and not b else len(a & b) / len(a | b)


def literal_keys(literals):
    return [(c.feature_index, c.operator, round(float(c.threshold), 9)) for c in literals]


class Evaluator:
    """The only place where methods get their numbers. Every method goes through it."""

    def __init__(self, model, X_eval, X_background, boxes, seed):
        self.model = model
        self.E = X_eval
        self.E_pred = model.predict(X_eval)
        self.B = X_background
        self.B_pred = model.predict(X_background)
        self.boxes = boxes
        self.range_low = np.min(X_background, axis=0)
        self.range_high = np.max(X_background, axis=0)
        self.rng = np.random.default_rng([seed, 7])
        self.rows_for_sufficiency = X_background[
            self.rng.integers(0, len(X_background), N_SUFFICIENCY_ROWS)
        ]

    def feature_set_sufficiency(self, features, x, c):
        """P(f(z) = c) when z keeps x on these features and takes the rest from real rows."""
        z = self.rows_for_sufficiency.copy()
        if features:
            z[:, list(features)] = x[list(features)]
        return float((self.model.predict(z) == c).mean())

    def rule_numbers(self, literals, row, x, c):
        """Metrics of a rule on E without the explained row itself."""
        mask = Rule(conditions=list(literals)).evaluate_batch(self.E)
        mask = mask.copy()
        mask[row] = False
        n = int(mask.sum())
        k = int((self.E_pred[mask] == c).sum())
        mask_b = Rule(conditions=list(literals)).evaluate_batch(self.B)
        n_b = int(mask_b.sum())
        k_b = int((self.B_pred[mask_b] == c).sum())
        low, high = wilson(k, n)
        base = float((self.E_pred == c).mean())
        precision = k / n if n else float("nan")
        out = dict(
            length=len(literals),
            n_features=len({cond.feature_index for cond in literals}),
            support_E=n,
            precision_E=precision,
            wilson_low=low,
            wilson_high=high,
            determined=n >= MIN_SUPPORT,
            below_tau_certain=bool(n >= MIN_SUPPORT and high < TAU),
            coverage_E=n / max(1, len(self.E) - 1),
            lift=precision / base if n and base > 0 else float("nan"),
            additive_lift=precision - base if n else float("nan"),
            support_B=n_b,
            precision_B=k_b / n_b if n_b else float("nan"),
            base_rate=base,
            true_on_x=bool(Rule(conditions=list(literals)).evaluate(x)),
            empty=len(literals) == 0,
        )
        if self.boxes is not None:
            out["sufficient"] = self.boxes.is_sufficient(literals, c)
            out["minimal"] = self.boxes.is_minimal(literals, c)
            out["uniform_precision"] = self.boxes.uniform_precision(literals, c, self.range_low, self.range_high)
        return out


def run_job(job):
    dataset, model_name, seed, skip_slow = job
    path = RAW_DIR / f"{dataset}__{model_name}__{seed}.csv.gz"
    if path.exists():
        return dataset, model_name, seed, "exists"
    started = time.time()
    warnings.filterwarnings("ignore")
    try:
        rows, quality = _run_job(dataset, model_name, seed, skip_slow)
    except Exception:
        (OUT_DIR / "errors").mkdir(parents=True, exist_ok=True)
        (OUT_DIR / "errors" / f"{dataset}__{model_name}__{seed}.txt").write_text(traceback.format_exc())
        return dataset, model_name, seed, "failed"
    frame = pd.DataFrame(rows)
    temporary = path.with_suffix(".tmp.gz")
    frame.to_csv(temporary, index=False, compression="gzip", float_format="%.6g")
    temporary.rename(path)
    (RAW_DIR / f"{dataset}__{model_name}__{seed}.model.json").write_text(
        json.dumps({**quality, "seconds": time.time() - started})
    )
    return dataset, model_name, seed, f"{time.time() - started:.0f}s"


def _run_job(dataset, model_name, seed, skip_slow):
    X, y = load_table(dataset)
    train, background, evaluation = split(X, y, seed)
    pre = Preprocessor().fit(X.iloc[train])
    X_train, X_bg, X_eval = (pre.transform(X.iloc[idx]) for idx in (train, background, evaluation))
    y_train, y_eval = y[train], y[evaluation]

    model = MODELS[model_name](seed).fit(X_train, y_train)
    quality = model_quality(model, X_eval, y_eval)
    quality.update(dataset=dataset, model=model_name, seed=seed, n_features=X_train.shape[1],
                   n_train=len(train), n_background=len(background), n_eval=len(evaluation))

    is_tree = model_name.startswith("DT")
    if is_tree:
        quality.update(leaves=int(model.get_n_leaves()), depth=int(model.get_depth()))

    instances = pick_instances(model.predict(X_eval), seed)
    boxes = TreeBoxes(model) if is_tree else None
    evaluator = Evaluator(model, X_eval, X_bg, boxes, seed)
    methods = TreeMethods(model, X_bg, X_train, y_train) if is_tree else ForestMethods(model, X_bg)
    stochastic = Stochastic(model, X_bg, pre.names)
    anchor_name = methods.NAMES[1] if is_tree else methods.NAMES[0]
    rng = np.random.default_rng([seed, 11])

    leaf_cache = {}
    rows = []
    for repeat_index, row in enumerate(instances):
        x = X_eval[row]
        c = model.predict(x.reshape(1, -1))[0]
        common = dict(dataset=dataset, model=model_name, seed=seed, instance=int(row), predicted=int(c))
        leaf = int(model.apply(x.reshape(1, -1))[0]) if is_tree else None

        results = {}
        for name in methods.NAMES:
            key = (name, leaf)
            by_leaf = is_tree and name not in methods.NOT_BY_LEAF
            if by_leaf and key in leaf_cache:
                results[name] = leaf_cache[key]
            else:
                begin = time.perf_counter_ns()
                try:
                    literals, status = methods.explain(name, x, c), "ok"
                except TimeoutError:
                    literals, status = [], "timeout"
                except Exception as error:
                    literals, status = [], f"error: {type(error).__name__}"
                results[name] = (literals, time.perf_counter_ns() - begin, status)
                if by_leaf:
                    leaf_cache[key] = results[name]

        # Everything with a fixed size takes k from GPE's own rule on this instance
        gpe_literals = results[anchor_name][0]
        k = max(1, len({cond.feature_index for cond in gpe_literals}))

        begin = time.perf_counter_ns()
        _, shap_features = stochastic.shap_top(x, k)
        shap_ns = time.perf_counter_ns() - begin

        if not skip_slow:
            begin = time.perf_counter_ns()
            try:
                lime_literals, lime_features = stochastic.lime(x, k, seed)
                results["lime_topk"] = (lime_literals, time.perf_counter_ns() - begin, "ok")
            except Exception as error:
                results["lime_topk"] = ([], 0, f"error: {type(error).__name__}")
                lime_features = []
            begin = time.perf_counter_ns()
            try:
                anchor_literals, anchor_features = stochastic.anchors(x, seed)
                results["anchors"] = (anchor_literals, time.perf_counter_ns() - begin, "ok")
            except Exception as error:
                results["anchors"] = ([], 0, f"error: {type(error).__name__}")
                anchor_features = []

        for name, (literals, ns, status) in results.items():
            features = sorted({cond.feature_index for cond in literals})
            out = dict(common, method=name, status=status, time_ms=ns / 1e6)
            out.update(evaluator.rule_numbers(literals, row, x, c))
            out["feature_sufficiency"] = evaluator.feature_set_sufficiency(features, x, c)
            rows.append(out)

        # Attribution methods have no region: they only name features
        rows.append(dict(common, method="treeshap_topk", status="ok", time_ms=shap_ns / 1e6,
                         n_features=len(shap_features),
                         feature_sufficiency=evaluator.feature_set_sufficiency(shap_features, x, c)))
        random_features = rng.choice(X_eval.shape[1], min(k, X_eval.shape[1]), replace=False).tolist()
        rows.append(dict(common, method="random_topk", status="ok", time_ms=0.0, n_features=len(random_features),
                         feature_sufficiency=evaluator.feature_set_sufficiency(random_features, x, c)))

        if repeat_index < N_REPEAT_INSTANCES:
            rows.extend(_stability(methods, stochastic, evaluator, model, x, c, k, common, results,
                                   is_tree, leaf_cache, rng, skip_slow))
    return rows, quality


def _stability(methods, stochastic, evaluator, model, x, c, k, common, results, is_tree, leaf_cache, rng, skip_slow):
    """Same x rerun (Consistency) and close neighbours of x (Continuity), on features and literals."""
    scale = np.std(evaluator.B, axis=0)
    neighbours = []
    while len(neighbours) < N_NEIGHBOURS:
        candidate = x + rng.normal(0, 0.05 * scale)
        if model.predict(candidate.reshape(1, -1))[0] == c:
            neighbours.append(candidate)
        elif rng.random() < 0.02:
            break

    rows = []
    def record(name, kind, reference, others):
        for other in others:
            rows.append(dict(common, method=name, stability=kind,
                             jaccard_features=jaccard({a[0] for a in reference}, {a[0] for a in other}),
                             jaccard_literals=jaccard(reference, other)))

    for name in methods.NAMES:
        if results[name][2] != "ok" or name == "pyxai_minimal":
            continue
        reference = literal_keys(results[name][0])
        try:
            others = [literal_keys(methods.explain(name, z, c)) for z in neighbours]
        except Exception:
            continue
        record(name, "continuity", reference, others)

    if not skip_slow:
        for name, call in (("lime_topk", lambda z, s: stochastic.lime(z, k, s)[0]),
                           ("anchors", lambda z, s: stochastic.anchors(z, s)[0])):
            try:
                reference = literal_keys(results[name][0])
                record(name, "consistency", reference,
                       [literal_keys(call(x, 1000 + r)) for r in range(N_RERUNS)])
                record(name, "continuity", reference,
                       [literal_keys(call(z, common["seed"])) for z in neighbours])
            except Exception:
                pass
    return rows


def write_environment():
    import scipy
    import shap
    import sklearn

    import gpe

    def text(*command):
        return subprocess.run(command, cwd=ROOT, capture_output=True, text=True).stdout.strip()

    (OUT_DIR / "environment.json").write_text(json.dumps({
        "gpe": gpe.__version__,
        "git_sha": text("git", "rev-parse", "HEAD"),
        "git_dirty": bool(text("git", "status", "--porcelain", "gpe", "baselines", "experiments/bench2026")),
        "python": platform.python_version(),
        "numpy": np.__version__, "scipy": scipy.__version__, "sklearn": sklearn.__version__,
        "pandas": pd.__version__, "shap": shap.__version__,
        "machine": platform.platform(), "processor": platform.processor(),
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
        "pip_freeze": text(str(Path(os.sys.executable)), "-m", "pip", "freeze").splitlines(),
    }, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--datasets", nargs="*", default=list(DATASETS))
    parser.add_argument("--models", nargs="*", default=list(MODELS))
    parser.add_argument("--seeds", nargs="*", type=int, default=list(range(10)))
    parser.add_argument("--skip-slow", action="store_true", help="Without LIME and Anchors")
    args = parser.parse_args()

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    lock_datasets(sorted(set(args.datasets)))
    write_environment()
    jobs = [(d, m, s, args.skip_slow) for d in args.datasets for m in args.models for s in args.seeds]
    started = time.time()
    # A worker killed from outside (out of memory) breaks the pool: stop with an error instead of waiting forever
    # for its job. Finished runs are kept, so running the same command again resumes.
    try:
        with ProcessPoolExecutor(args.workers) as pool:
            futures = [pool.submit(run_job, job) for job in jobs]
            for i, future in enumerate(as_completed(futures), 1):
                print(f"[{i}/{len(jobs)}] {time.time() - started:.0f}s {future.result()}", flush=True)
    except BrokenProcessPool:
        print("A worker died (out of memory?). Run the same command again to resume.", flush=True)
        raise SystemExit(3)


if __name__ == "__main__":
    main()
