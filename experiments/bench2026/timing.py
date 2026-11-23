"""
Latency of one explanation on a quiet machine, in one thread. Separate from run.py on purpose.

3 warm-up calls, then the median of 5 calls per instance. Refuses to start under load
unless --force is given, and records the load before and after, so a noisy number
can be told apart from a clean one.

    python -m experiments.bench2026.timing
Output: experiments/results_bench2026/timing.csv and timing_summary.csv

Each (dataset, model, seed) block runs in its own process and is written to
timing_parts/ as soon as it finishes, so a crash costs one block, not the run:
a restart skips the blocks already on disk. A block that dies (out of memory,
an exception) is logged as FAILED and the run goes on; timing.csv is built
from the parts at the end.
"""

import argparse
import os
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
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
    X_train, X_bg, X_eval = (
        pre.transform(X.iloc[i]) for i in (train, background, evaluation)
    )
    model = MODELS[model_name](seed).fit(X_train, y[train])
    rows = pick_instances(model.predict(X_eval), seed, per_class=PER_CLASS)
    is_tree = model_name.startswith("DT")
    methods = (
        TreeMethods(model, X_bg, X_train, y[train])
        if is_tree
        else ForestMethods(model, X_bg)
    )
    stochastic = Stochastic(model, X_bg, pre.names)
    calls = {
        name: (lambda x, c, name=name: methods.explain(name, x, c))
        for name in methods.NAMES
    }
    calls["treeshap_topk"] = lambda x, c: stochastic.shap_top(x, 3)
    calls["lime_topk"] = lambda x, c: stochastic.lime(x, 3, seed)
    calls["anchors"] = lambda x, c: stochastic.anchors(x, seed)

    out = []
    if is_tree:
        started = time.perf_counter_ns()
        table = compile_explanations(GPEExplainer(model, min_precision=TAU), X_bg)
        compile_ms = (time.perf_counter_ns() - started) / 1e6
        calls["gpe_compiled_lookup"] = lambda x, c: table.explain(x)
        out.append(
            dict(
                dataset=dataset,
                model=model_name,
                seed=seed,
                instance=-1,
                method="gpe_compile_all_leaves",
                time_ms=compile_ms,
                leaves=int(model.get_n_leaves()),
            )
        )

    for row in rows:
        x = X_eval[row]
        c = model.predict(x.reshape(1, -1))[0]
        for name, call in calls.items():
            try:
                ms = measure(lambda: call(x, c))
                status = "ok"
            except Exception as error:
                ms, status = float("nan"), type(error).__name__
            out.append(
                dict(
                    dataset=dataset,
                    model=model_name,
                    seed=seed,
                    instance=int(row),
                    method=name,
                    time_ms=ms,
                    status=status,
                )
            )
    return out


def summarize(frame):
    """Median over instances inside a dataset, then the median and IQR over datasets."""
    per_instance = frame[frame["instance"] >= 0]
    per_dataset = (
        per_instance.groupby(["model", "method", "dataset"])["time_ms"]
        .median()
        .reset_index()
    )
    return (
        per_dataset.groupby(["model", "method"])["time_ms"]
        .agg(
            median="median",
            q25=lambda v: v.quantile(0.25),
            q75=lambda v: v.quantile(0.75),
            p95=lambda v: v.quantile(0.95),
            n_datasets="count",
        )
        .reset_index()
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="*", default=list(DATASETS))
    parser.add_argument("--models", nargs="*", default=list(MODELS))
    parser.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    parser.add_argument(
        "--force",
        action="store_true",
        help="Run under load; the file is named accordingly",
    )
    args = parser.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    warnings.filterwarnings("ignore")

    load = os.getloadavg()[0]
    if load > MAX_LOAD and not args.force:
        raise SystemExit(
            f"Load average {load:.1f} is above {MAX_LOAD}: this would not be a timing result"
        )

    suffix = "_under_load" if args.force else ""
    parts_dir = OUT_DIR / f"timing_parts{suffix}"
    parts_dir.mkdir(exist_ok=True)
    blocks = [(d, m, s) for d in args.datasets for m in args.models for s in args.seeds]
    failed = []
    for dataset, model_name, seed in blocks:
        path = parts_dir / f"{dataset}__{model_name}__{seed}.csv"
        if path.exists():
            print(dataset, model_name, seed, "done earlier", flush=True)
            continue
        before = os.getloadavg()[0]
        # a fresh process per block: memory is returned after each one, and an OOM kill stays local
        try:
            with ProcessPoolExecutor(max_workers=1) as pool:
                part = pool.submit(time_one, dataset, model_name, seed).result()
        except (BrokenProcessPool, Exception) as error:
            failed.append((dataset, model_name, seed))
            print(
                dataset,
                model_name,
                seed,
                "FAILED",
                type(error).__name__,
                error,
                flush=True,
            )
            continue
        after = os.getloadavg()[0]
        frame = pd.DataFrame(
            [dict(item, load_before=before, load_after=after) for item in part]
        )
        tmp = path.with_suffix(".tmp")
        frame.to_csv(tmp, index=False, float_format="%.5g")
        tmp.replace(path)
        print(dataset, model_name, seed, f"load {before:.1f}->{after:.1f}", flush=True)

    done = [parts_dir / f"{d}__{m}__{s}.csv" for d, m, s in blocks]
    frame = pd.concat([pd.read_csv(p) for p in done if p.exists()], ignore_index=True)
    frame.to_csv(OUT_DIR / f"timing{suffix}.csv", index=False, float_format="%.5g")
    summarize(frame).to_csv(
        OUT_DIR / f"timing_summary{suffix}.csv", index=False, float_format="%.4g"
    )
    print(
        f"blocks: {len(blocks) - len(failed)} of {len(blocks)}; failed: {failed}",
        flush=True,
    )
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
