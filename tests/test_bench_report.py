"""Statistics of the benchmark report, against reference implementations and hand-made data."""

import json

import numpy as np
import pandas as pd
import pytest

from experiments.bench2026.report import (
    apply_gate,
    bayesian_pair,
    benjamini_hochberg,
    build,
    compare_to_reference,
    dataset_values,
    holm,
    instance_values,
)


def rows(**kwargs):
    base = dict(dataset="d", model="DT-6", seed=0, instance=0, predicted=0, method="m", status="ok",
                n_features=2.0, length=2.0, support_E=100.0, precision_E=0.9, determined=True,
                below_tau_certain=False, coverage_E=0.1, additive_lift=0.1, stability=np.nan,
                feature_sufficiency=0.9, sufficient=True, minimal=False, empty=False, uniform_precision=0.5,
                jaccard_features=np.nan, jaccard_literals=np.nan)
    base.update(kwargs)
    return base


class TestAdjustments:
    def test_holm_and_bh_match_statsmodels(self):
        multipletests = pytest.importorskip("statsmodels.stats.multitest").multipletests
        p = np.array([0.001, 0.04, 0.03, 0.5, 0.0005, 0.2])
        assert holm(p) == pytest.approx(multipletests(p, method="holm")[1])
        assert benjamini_hochberg(p) == pytest.approx(multipletests(p, method="fdr_bh")[1])

    def test_nan_is_left_out_of_the_family(self):
        out = holm([0.01, np.nan, 0.02])
        assert out[0] == pytest.approx(0.02) and np.isnan(out[1]) and out[2] == pytest.approx(0.02)


class TestAggregation:
    def test_classes_weigh_the_same_whatever_their_size(self):
        data = [rows(predicted=0, instance=i, n_features=1.0) for i in range(9)] + [rows(predicted=1, instance=9, n_features=3.0)]
        values = dataset_values(instance_values(pd.DataFrame(data)))
        assert values["n_features"].iloc[0] == pytest.approx(2.0)

    def test_seeds_average_after_classes(self):
        data = [rows(seed=0, n_features=1.0), rows(seed=1, n_features=3.0), rows(seed=1, n_features=3.0, instance=1)]
        assert dataset_values(instance_values(pd.DataFrame(data)))["n_features"].iloc[0] == pytest.approx(2.0)

    def test_undetermined_precision_is_not_averaged_in(self):
        data = [rows(precision_E=1.0, determined=False, support_E=3.0), rows(precision_E=0.8, instance=1)]
        main = instance_values(pd.DataFrame(data))
        values = dataset_values(main)
        assert values["precision_E"].iloc[0] == pytest.approx(0.8)
        assert values["share_undetermined"].iloc[0] == pytest.approx(0.5)

    def test_failed_explanations_are_counted_and_not_measured(self):
        data = [rows(status="timeout", n_features=0.0, empty=True), rows(n_features=4.0, instance=1)]
        values = dataset_values(instance_values(pd.DataFrame(data)))
        assert values["share_failed"].iloc[0] == pytest.approx(0.5)
        assert values["n_features"].iloc[0] == pytest.approx(4.0)
        assert values["empty"].iloc[0] == pytest.approx(0.0)

    def test_attribution_rows_have_no_region_numbers(self):
        data = [dict(dataset="d", model="DT-6", seed=0, instance=0, predicted=0, method="treeshap_topk",
                     status="ok", n_features=2.0, feature_sufficiency=0.8, stability=np.nan), rows()]
        values = dataset_values(instance_values(pd.DataFrame(data))).set_index("method")
        assert np.isnan(values.loc["treeshap_topk", "precision_E"])
        assert np.isnan(values.loc["treeshap_topk", "share_undetermined"])
        assert values.loc["treeshap_topk", "feature_sufficiency"] == pytest.approx(0.8)

    def test_gate_removes_only_the_failed_run(self):
        data = pd.DataFrame([rows(seed=0), rows(seed=1)])
        models = pd.DataFrame([dict(dataset="d", model="DT-6", seed=0, gate_passed=False),
                               dict(dataset="d", model="DT-6", seed=1, gate_passed=True)])
        assert apply_gate(data, models)["seed"].tolist() == [1]


class TestComparison:
    def make(self, shift, n=15, seed=0):
        rng = np.random.default_rng(seed)
        base = rng.normal(3, 1, n)
        records = []
        for i in range(n):
            records.append(dict(dataset=f"d{i}", method="ref", n_features=base[i]))
            records.append(dict(dataset=f"d{i}", method="other", n_features=base[i] + shift + rng.normal(0, 0.01)))
            records.append(dict(dataset=f"d{i}", method="third", n_features=base[i] + 2 * shift + rng.normal(0, 0.01)))
        return pd.DataFrame(records)

    def test_real_difference_is_found_with_its_sign(self):
        friedman, table = compare_to_reference(self.make(1.0), "n_features", "ref")
        row = table.set_index("method").loc["other"]
        assert friedman < 1e-3
        assert row["median_difference"] == pytest.approx(-1.0, abs=0.05)
        assert row["ci_low"] <= -1.0 + 0.05 and row["ci_high"] >= -1.0 - 0.05
        # Exact minimum for n = 15 is 2 / 2^15 = 6.1e-5
        assert row["p"] == pytest.approx(2 / 2 ** 15, rel=0.01)

    def test_no_difference_gives_no_finding(self):
        rng = np.random.default_rng(1)
        records = [dict(dataset=f"d{i}", method=m, n_features=rng.normal()) for i in range(15) for m in ("ref", "other", "third")]
        _, table = compare_to_reference(pd.DataFrame(records), "n_features", "ref")
        assert (table["p_holm"] > 0.05).all()

    def test_identical_methods_have_p_one(self):
        data = self.make(0.0).assign(n_features=lambda f: f["dataset"].str[1:].astype(float))
        _, table = compare_to_reference(data, "n_features", "ref")
        assert (table["p"] == 1.0).all()

    def test_bayesian_probabilities_sum_to_one_and_follow_the_data(self):
        pytest.importorskip("baycomp")
        rng = np.random.default_rng(0)
        a = rng.normal(0.9, 0.02, 15)
        p_a, p_rope, p_b = bayesian_pair(a + 0.1, a, rope=0.01)
        assert p_a + p_rope + p_b == pytest.approx(1.0)
        assert p_a > 0.9
        p_a, p_rope, p_b = bayesian_pair(a + rng.normal(0, 1e-4, 15), a, rope=0.01)
        assert p_rope > 0.9


def test_case_studies_stay_out_of_the_tests(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    for name in ("d0", "d1", "d2", "d3", "d4", "credit-risk"):
        records = [rows(dataset=name, method=m, instance=i, n_features=1000.0 if name == "credit-risk" else 2.0 + j)
                   for j, m in enumerate(("gpe_core", "axp")) for i in range(3)]
        pd.DataFrame(records).to_csv(raw / f"{name}__DT-6__0.csv.gz", index=False)
        (raw / f"{name}__DT-6__0.model.json").write_text(json.dumps(dict(
            dataset=name, model="DT-6", seed=0, gate_passed=True, accuracy=0.8, balanced_accuracy=0.7,
            roc_auc=0.8, auprc=0.6, predicted_minority_share=0.3, minority_share=0.3)))
    out = build(raw, tmp_path / "tables")
    assert set(pd.read_csv(out / "case_studies.csv")["dataset"]) == {"credit-risk"}
    assert "credit-risk" not in set(pd.read_csv(out / "by_dataset.csv")["dataset"])
    tests = pd.read_csv(out / "wilcoxon_vs_reference.csv")
    assert tests[tests["metric"] == "n_features"]["n_datasets"].iloc[0] == 5


def test_build_writes_every_table_end_to_end(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    rng = np.random.default_rng(0)
    for d in range(6):
        records = []
        for method, shift in (("gpe_core", 0), ("lmpaxp_empirical", 1), ("certified_exact", 2)):
            for i in range(8):
                records.append(rows(dataset=f"d{d}", instance=i, predicted=i % 2, method=method,
                                    n_features=2 + shift + rng.normal(0, 0.1), precision_E=0.9 + 0.01 * shift))
        records.append(dict(rows(dataset=f"d{d}", method="gpe_core"), stability="continuity", jaccard_features=0.5, jaccard_literals=0.25))
        pd.DataFrame(records).to_csv(raw / f"d{d}__DT-6__0.csv.gz", index=False)
        (raw / f"d{d}__DT-6__0.model.json").write_text(json.dumps(dict(
            dataset=f"d{d}", model="DT-6", seed=0, gate_passed=True, accuracy=0.8, balanced_accuracy=0.7,
            roc_auc=0.8, auprc=0.6, predicted_minority_share=0.3, minority_share=0.3)))
    out = build(raw, tmp_path / "tables")
    expected = {"by_dataset.csv", "by_method.csv", "wilcoxon_vs_reference.csv", "friedman.csv", "stability.csv",
                "bayesian_key_pairs.csv", "excluded_models.csv", "n3_uniform_vs_empirical.csv", "status.csv"}
    assert expected <= {path.name for path in out.iterdir()}
    tests = pd.read_csv(out / "wilcoxon_vs_reference.csv")
    row = tests[(tests["metric"] == "n_features") & (tests["method"] == "lmpaxp_empirical")].iloc[0]
    assert row["median_difference"] == pytest.approx(-1.0, abs=0.2)
    assert pd.read_csv(out / "stability.csv")["jaccard_literals"].iloc[0] == pytest.approx(0.25)
