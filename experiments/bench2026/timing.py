"""
Latency of one explanation on a quiet machine, in one thread. Separate from run.py on purpose.

3 warm-up calls, then the median of 5 calls per instance. Refuses to start under load
unless --force is given, and records the load before and after, so a noisy number
can be told apart from a clean one.

    python -m experiments.bench2026.timing
Output: experiments/results_bench2026/timing.csv and timing_summary.csv
"""

import argparse
import os
import time
import warnings
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np
import pandas as pd

from gpe import GPEExplainer, compile_explanations

from .data import DATASETS, MODELS, Preprocessor, load_table, pick_instances, split
from .explainers import ForestMethods, Stochastic, TAU, TreeMethods

OUT_DIR = Path(__file__).resolve().parent.parent / "results_bench2026"
MAX_LOAD = 2.0
WARMUP, REPEATS = 3, 5
PER_CLASS = 25


def measure(call):
    for _ in range(WARMUP):
        call()
    samples = []
    for _ in range(REPEATS):
        begin = time.perf_counter_ns()
        call()
        samples.append(time.perf_counter_ns() - begin)
    return float(np.median(samples)) / 1e6


def time_one(dataset, model_name, seed):
    X, y = load_table(dataset)
    train, background, evaluation = split(X, y, seed)
    pre = Preprocessor().fit(X.iloc[train])
    X_train, X_bg, X_eval = (pre.transform(X.iloc[i]) for i in (train, background, evaluation))
    model = MODELS[model_name](seed).fit(X_train, y[train])
    rows = pick_instances(model.predict(X_eval), seed, per_class=PER_CLASS)
    is_tree = model_name.startswith("DT")
    methods = TreeMethods(model, X_bg, X_train, y[train]) if is_tree else ForestMethods(model, X_bg)
    stochastic = Stochastic(model, X_bg, pre.names)
    calls = {name: (lambda x, c, name=name: methods.explain(name, x, c)) for name in methods.NAMES}
    calls["treeshap_topk"] = lambda x, c: stochastic.shap_top(x, 3)
    calls["lime_topk"] = lambda x, c: stochastic.lime(x, 3, seed)
    calls["anchors"] = lambda x, c: stochastic.anchors(x, seed)

    out = []
    if is_tree:
        started = time.perf_counter_ns()
        table = compile_explanations(GPEExplainer(model, min_precision=TAU), X_bg)
        compile_ms = (time.perf_counter_ns() - started) / 1e6
        calls["gpe_compiled_lookup"] = lambda x, c: table.explain(x)
        out.append(dict(dataset=dataset, model=model_name, seed=seed, instance=-1, method="gpe_compile_all_leaves",
                        time_ms=compile_ms, leaves=int(model.get_n_leaves())))

    for row in rows:
        x = X_eval[row]
        c = model.predict(x.reshape(1, -1))[0]
        for name, call in calls.items():
            try:
                ms = measure(lambda: call(x, c))
                status = "ok"
            except Exception as error:
                ms, status = float("nan"), type(error).__name__
            out.append(dict(dataset=dataset, model=model_name, seed=seed, instance=int(row), method=name,
                            time_ms=ms, status=status))
    return out


def summarize(frame):
    """Median over instances inside a dataset, then the median and IQR over datasets."""
    per_instance = frame[frame["instance"] >= 0]
    per_dataset = per_instance.groupby(["model", "method", "dataset"])["time_ms"].median().reset_index()
    return per_dataset.groupby(["model", "method"])["time_ms"].agg(
        median="median",
        q25=lambda v: v.quantile(0.25),
        q75=lambda v: v.quantile(0.75),
        p95=lambda v: v.quantile(0.95),
        n_datasets="count",
    ).reset_index()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="*", default=list(DATASETS))
    parser.add_argument("--models", nargs="*", default=list(MODELS))
    parser.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    parser.add_argument("--force", action="store_true", help="Run under load; the file is named accordingly")
    args = parser.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    warnings.filterwarnings("ignore")

    load = os.getloadavg()[0]
    if load > MAX_LOAD and not args.force:
        raise SystemExit(f"Load average {load:.1f} is above {MAX_LOAD}: this would not be a timing result")

    rows = []
    for dataset in args.datasets:
        for model_name in args.models:
            for seed in args.seeds:
                before = os.getloadavg()[0]
                part = time_one(dataset, model_name, seed)
                after = os.getloadavg()[0]
                rows.extend(dict(item, load_before=before, load_after=after) for item in part)
                print(dataset, model_name, seed, f"load {before:.1f}->{after:.1f}", flush=True)
    suffix = "_under_load" if args.force else ""
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT_DIR / f"timing{suffix}.csv", index=False, float_format="%.5g")
    summarize(frame).to_csv(OUT_DIR / f"timing_summary{suffix}.csv", index=False, float_format="%.4g")


if __name__ == "__main__":
    main()
