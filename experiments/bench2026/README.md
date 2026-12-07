# bench2026

Comparison of local explanation methods for tree models on 15 OpenML datasets.
Every number in the thesis tables comes from here, by these commands:

```bash
./experiments/bench2026/run_all.sh     # all stages, resumable; progress in results_bench2026/DONE.txt
```

A run takes up to 2.7 GB of memory, so by default `run_all.sh` starts one worker per 2.7 GB after 2 GB for the
system (5 on 16 GB, 8 on 24 GB); `WORKERS=n` overrides. A worker killed for memory stops the stage with an error, and the stage is retried
up to three times; finished runs are kept. To split across machines, give each a set of seeds, e.g.
`SEEDS="0 1 2 3" ./experiments/bench2026/run_all.sh`; such a shard skips report and timing. Copy every `raw/`
into one folder, then run `report` and, on an idle machine, `timing`.

Stages, each also runnable alone:

```bash
python -m experiments.bench2026.run --workers 12      # results_bench2026/raw/, resumable
python -m experiments.bench2026.report                # results_bench2026/tables/
python -m experiments.bench2026.timing                # on an idle machine; refuses under load
```

Case studies: Credit Risk, Credit Card Fraud and Lending Club (finished loans only, features known at issue),
decision trees only, reported in `tables/case_studies.csv` and left out of the tests across datasets.
Lending Club runs last with 2 workers because of memory; its duration has not been measured.

## Protocol

- **Split:** T/B/E, stratified, 60/20/20 from 5000 rows, 50/25/25 below. Seeds 0-9. No method sees E.
- **Models:** DT-6, DT-12, RF-25, RF-100, as defined in `data.py`.
- **Instances:** up to 100 rows of E per predicted class, the same rows for all methods.
- **Quality gate:** balanced accuracy on E of at least 0.60, and the share of predicted minority class of at
  least half its true share. Failed runs leave the analysis and are listed in `tables/excluded_models.csv`.
- **Held-out precision:** on E without the explained row. Under 30 rows it is undetermined: reported as a
  share and never averaged in as 1.0.
- **Inference:** the unit is the dataset. Friedman, then two-sided Wilcoxon against the reference with Holm per
  metric, BH across metrics, median paired difference with a bootstrap interval. Bayesian signed-rank with
  ROPE for the key pairs: 0.01 for precision, 0.25 for length.

## Methods

| Name | What it is |
|---|---|
| `full_path` | Simplified decision path |
| `gpe_core` | GPE on B, tau = 0.95 |
| `gpe_it` | GPE-IT on B |
| `gpe_wilson` | GPE-Core with a Wilson lower bound in place of the estimate, no family correction |
| `certified_exact` | Certified-GPE, exhaustive, delta = 0.05 |
| `certified_chain` | Certified-GPE, fixed sequence |
| `gpe_feature_unit` | Ablation: GPE's search and measure, deleting whole features |
| `axp` | Subset-minimal abductive explanation (Izza et al., 2020) |
| `lmpaxp_uniform` | Locally minimal probabilistic AXp, uniform measure over observed ranges |
| `lmpaxp_empirical` | The same search under the empirical measure on B |
| `c45rules` | C4.5rules-style pruning on training labels |
| `pyxai_sufficient`, `pyxai_minimal` | PyXAI 2.0.1 |
| `gpe_ensemble`, `ensemble_candidates`, `pyxai_majoritary` | Forests only |
| `lime_topk` | LIME, 5000 samples; the rule is the quartile bins of its top k features |
| `anchors` | anchor-exp at 0.95 |
| `treeshap_topk`, `random_topk` | Features only, compared on feature-set sufficiency; random is the null |

k for fixed-size methods is the number of distinct features in GPE's rule for the same instance.

## Departures from the design in `admin/ресерч_GPE_2026-10-30/D_code_benchmarks.md`

1. **Gate:** the design also asked for balanced accuracy of at least the majority share. That cannot hold on
   imbalanced tables (0.93 on Give Me Some Credit), so it is dropped.
2. **Uniform precision** is computed exactly over the boxes rather than by 2000 samples, over observed ranges,
   which is the numeric analogue of the measure in Izza et al.
3. **Feature-set sufficiency** fills unfixed features from 1000 real rows of B rather than from independent
   marginals, so dependence among them is kept.
4. **LmPAXp:** no differential test against `praxp`, whose input is its own `.dt` format and z3 encodings. The
   search was compared by reading `src/lmpxp.py::delete()`; the differences are in the docstring of `lmpaxp`.
   Correctness is checked by brute force in `tests/test_bench_engine.py`.
5. **Formal forest baselines left out:** RFxpl and PyXAI's `sufficient_reason` for forests. PyXAI's needs
   MUSER, which it refuses on macOS. The formal claims of the thesis concern single trees; forests have only
   `pyxai_majoritary`, which is what Audemard et al. offer at this scale.
6. **Stability:** on the first 10 instances of each run, to bound the cost of Anchors and LIME. `pyxai_minimal`
   is not rerun for it.

## Known behaviour of baselines

- `pyxai_minimal`: `minimal_sufficient_reason` returns `()` on some instances with several sufficient reasons,
  and PyXAI's own `is_sufficient_reason` rejects that answer. It repeats on the same instance. Seen on macOS 26
  with PyXAI 2.0.1. Such rows have status `error: EmptyReason` and count in `share_failed`.
- `pyxai_minimal` is minimal in PyXAI's binary literals, one per threshold of the tree, not in features or in
  the conditions we report. `f2 > 0.796` counts as two literals when the tree also splits at 0.791, so the minimal
  reason can have more features than `pyxai_sufficient` (1 of 40 instances in `tests/test_bench_engine.py` on
  Linux). On Linux it answers where macOS returned `()`.
- Numbers from `final_experiment.py` and the other older scripts belong to the published articles and to
  `gpe-framework` of that time. They are not comparable with this benchmark.

## Reproducibility

`results_bench2026/environment.json` stores the git SHA, a dirty flag, `pip freeze`, the OS and the thread
settings. `datasets.lock.json` pins each table by OpenML ID and content hash; a changed table stops the run.
