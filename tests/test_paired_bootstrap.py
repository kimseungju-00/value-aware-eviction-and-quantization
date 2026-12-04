import importlib.util
import pathlib

import numpy as np
import pytest

_EXP = pathlib.Path(__file__).resolve().parents[1] / "extension" / "code" / "experiments"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, _EXP / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def pb():
    return _load("paired_bootstrap")


def test_identical_scores_give_zero_diff_and_ci_containing_zero(pb):
    rng = np.random.default_rng(0)
    x = rng.random(50).tolist()
    r = pb.paired_bootstrap(x, list(x), n_boot=500, seed=0)
    assert r["mean_diff"] == 0.0
    assert r["ci_lo"] <= 0.0 <= r["ci_hi"]
    assert r["n"] == 50


def test_constant_offset_is_recovered_exactly_despite_large_shared_variance(pb):
    rng = np.random.default_rng(1)
    b = rng.random(100).tolist()
    a = [v + 0.1 for v in b]
    r = pb.paired_bootstrap(a, b, n_boot=500, seed=0)
    assert r["mean_diff"] == pytest.approx(0.1)
    assert r["ci_lo"] == pytest.approx(0.1)
    assert r["ci_hi"] == pytest.approx(0.1)
    assert r["ci_lo"] > 0


def test_same_seed_is_reproducible(pb):
    rng = np.random.default_rng(2)
    a, b = rng.random(40).tolist(), rng.random(40).tolist()
    r1 = pb.paired_bootstrap(a, b, n_boot=300, seed=7)
    r2 = pb.paired_bootstrap(a, b, n_boot=300, seed=7)
    assert r1 == r2


def test_failed_samples_are_dropped_pairwise(pb):
    a = [1.0, None, 3.0, 4.0]
    b = [0.0, 5.0, None, 2.0]
    r = pb.paired_bootstrap(a, b, n_boot=200, seed=0)
    assert r["n"] == 2
    assert r["mean_diff"] == pytest.approx((1.0 + 2.0) / 2)


def test_length_mismatch_raises(pb):
    with pytest.raises(ValueError, match="length"):
        pb.paired_bootstrap([1.0, 2.0], [1.0], n_boot=10)


def test_no_valid_pairs_raises(pb):
    with pytest.raises(ValueError, match="no valid"):
        pb.paired_bootstrap([None, 1.0], [2.0, None], n_boot=10)


def test_p_value_small_for_consistent_gap_and_large_for_symmetric_noise(pb):
    rng = np.random.default_rng(3)
    b = rng.random(100)
    consistent = pb.paired_bootstrap((b + 0.05 + 0.01 * rng.standard_normal(100)).tolist(),
                                     b.tolist(), n_boot=2000, seed=0)
    assert consistent["p_value"] < 0.01

    noise = rng.standard_normal(100) * 0.2
    symmetric = pb.paired_bootstrap((b + noise).tolist(), (b - noise).tolist(), n_boot=2000, seed=0)
    assert symmetric["p_value"] > 0.05


def test_macro_averages_task_means_not_pooled_samples(pb):
    a = {"A": [0.7] * 10, "B": [0.5] * 90}
    b = {"A": [0.5] * 10, "B": [0.5] * 90}
    r = pb.macro_paired_bootstrap(a, b, n_boot=200, seed=0)
    assert r["mean_diff"] == pytest.approx(0.1)
    assert r["per_task"]["A"]["mean_diff"] == pytest.approx(0.2)
    assert r["per_task"]["B"]["mean_diff"] == pytest.approx(0.0)


def test_macro_respects_task_subset_and_skips_none_pairs(pb):
    a = {"A": [1.0, None, 1.0], "B": [0.0, 0.0], "C": [9.0]}
    b = {"A": [0.0, 1.0, 0.0], "B": [0.0, 0.0], "C": [0.0]}
    r = pb.macro_paired_bootstrap(a, b, tasks=["A", "B"], n_boot=200, seed=0)
    assert set(r["per_task"]) == {"A", "B"}
    assert r["per_task"]["A"]["n"] == 2
    assert r["mean_diff"] == pytest.approx((1.0 + 0.0) / 2)


def test_macro_ci_contains_true_mean_and_is_ordered(pb):
    rng = np.random.default_rng(4)
    a, b = {}, {}
    for t in ("A", "B", "C"):
        base = rng.random(60)
        a[t] = (base + 0.03 + 0.05 * rng.standard_normal(60)).tolist()
        b[t] = base.tolist()
    r = pb.macro_paired_bootstrap(a, b, n_boot=1000, seed=0)
    assert r["ci_lo"] <= r["mean_diff"] <= r["ci_hi"]
    assert abs(r["mean_diff"] - 0.03) < 0.02
    assert r["ci_hi"] - r["ci_lo"] < 0.05


def _cond(rng, tasks=("A", "B"), n=40):
    return {t: rng.random(n).tolist() for t in tasks}


def test_pooled_of_identical_conditions_is_zero(pb):
    rng = np.random.default_rng(10)
    c = _cond(rng)
    r = pb.pooled_paired_bootstrap([c, c], [c, c], n_boot=200, seed=0)
    assert r["mean_diff"] == 0.0 and r["ci_lo"] <= 0.0 <= r["ci_hi"]


def test_pooled_estimate_is_the_mean_of_the_per_condition_offsets(pb):
    rng = np.random.default_rng(11)
    base = _cond(rng)
    a1 = {t: [v + 0.1 for v in s] for t, s in base.items()}
    a2 = {t: [v + 0.3 for v in s] for t, s in base.items()}
    r = pb.pooled_paired_bootstrap([a1, a2], [base, base], n_boot=200, seed=0)
    assert r["mean_diff"] == pytest.approx(0.2)
    assert r["ci_lo"] == pytest.approx(0.2) and r["ci_hi"] == pytest.approx(0.2)


def test_pooling_perfectly_correlated_conditions_does_not_narrow_the_ci(pb):
    rng = np.random.default_rng(12)
    a, b = _cond(rng), _cond(rng)
    single = pb.macro_paired_bootstrap(a, b, tasks=["A", "B"], n_boot=500, seed=3)
    pooled = pb.pooled_paired_bootstrap([a, a], [b, b], tasks=["A", "B"], n_boot=500, seed=3)
    assert pooled["mean_diff"] == pytest.approx(single["mean_diff"])
    assert pooled["ci_lo"] == pytest.approx(single["ci_lo"])
    assert pooled["ci_hi"] == pytest.approx(single["ci_hi"])


def test_pooled_drops_a_sample_index_if_any_condition_errored_on_it(pb):
    a1 = {"A": [1.0, None, 1.0, 1.0]}
    a2 = {"A": [1.0, 1.0, 1.0, 1.0]}
    b = {"A": [0.0, 0.0, 0.0, None]}
    r = pb.pooled_paired_bootstrap([a1, a2], [b, b], n_boot=100, seed=0)
    assert r["per_task"]["A"]["n"] == 2
    assert r["mean_diff"] == pytest.approx(1.0)


def test_pooled_rejects_mismatched_condition_counts(pb):
    c = {"A": [0.1, 0.2]}
    with pytest.raises(ValueError, match="condition"):
        pb.pooled_paired_bootstrap([c, c], [c], n_boot=10)


def test_pooled_cli_reads_conditions_from_result_files(pb, tmp_path, capsys):
    a1 = _write_result(tmp_path / "a1.json", "CriticalKV", "CriticalKV_5", {"qasper": [0.6] * 3})
    a2 = _write_result(tmp_path / "a2.json", "CriticalKV", "CriticalKV_10", {"qasper": [0.8] * 3})
    b1 = _write_result(tmp_path / "b1.json", "SnapKV", "SnapKV_5", {"qasper": [0.5] * 3})
    b2 = _write_result(tmp_path / "b2.json", "SnapKV", "SnapKV_10", {"qasper": [0.5] * 3})
    rc = pb.main(["pooled", "--pool-a", f"{a1}:CriticalKV:CriticalKV_5", f"{a2}:CriticalKV:CriticalKV_10",
                  "--pool-b", f"{b1}:SnapKV:SnapKV_5", f"{b2}:SnapKV:SnapKV_10", "--n-boot", "100"])
    out = capsys.readouterr().out
    assert rc == 0 and "MACRO" in out and "+0.2000" in out


def _write_result(path, method, row, tasks):
    import json

    task_blob = {}
    for t, s in tasks.items():
        entry = {"score": 0.0, "budget": None, "n": 0}
        if s is not None:
            entry["sample_scores"] = s
        task_blob[t] = entry
    path.write_text(json.dumps({
        "model": "m", "window": 32, "n": 3,
        "accuracy": {method: {row: {"keep": 0.1, "tasks": task_blob}}},
    }))
    return str(path)


def test_load_row_scores_returns_task_to_sample_scores(pb, tmp_path):
    p = _write_result(tmp_path / "r.json", "SnapKV", "SnapKV_10",
                      {"qasper": [0.1, None, 0.3], "trec": [1.0, 0.0, 1.0]})
    got = pb.load_row_scores(p, "SnapKV", "SnapKV_10")
    assert got == {"qasper": [0.1, None, 0.3], "trec": [1.0, 0.0, 1.0]}


def test_load_row_scores_refuses_result_files_without_sample_scores(pb, tmp_path):
    p = _write_result(tmp_path / "old.json", "SnapKV", "SnapKV_10", {"qasper": None})
    with pytest.raises(ValueError, match="sample_scores"):
        pb.load_row_scores(p, "SnapKV", "SnapKV_10")


def test_load_row_scores_only_requires_sample_scores_for_requested_tasks(pb, tmp_path):
    p = _write_result(tmp_path / "mixed.json", "SnapKV", "SnapKV_10",
                      {"qasper": [0.1, 0.2], "trec": None})
    assert pb.load_row_scores(p, "SnapKV", "SnapKV_10", tasks=["qasper"]) == {"qasper": [0.1, 0.2]}
    with pytest.raises(ValueError, match="sample_scores"):
        pb.load_row_scores(p, "SnapKV", "SnapKV_10", tasks=["qasper", "trec"])


def test_load_row_scores_names_a_requested_task_that_is_absent(pb, tmp_path):
    p = _write_result(tmp_path / "r.json", "SnapKV", "SnapKV_10", {"qasper": [0.1]})
    with pytest.raises(ValueError, match="musique"):
        pb.load_row_scores(p, "SnapKV", "SnapKV_10", tasks=["qasper", "musique"])


def test_cli_prints_macro_and_per_task_lines(pb, tmp_path, capsys):
    a = _write_result(tmp_path / "a.json", "CriticalKV", "CriticalKV_10",
                      {"qasper": [0.6, 0.6, 0.6], "trec": [1.0, 1.0, 1.0]})
    b = _write_result(tmp_path / "b.json", "SnapKV", "SnapKV_10",
                      {"qasper": [0.5, 0.5, 0.5], "trec": [1.0, 1.0, 1.0]})
    rc = pb.main([a, "CriticalKV", "CriticalKV_10", b, "SnapKV", "SnapKV_10",
                  "--n-boot", "200"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "MACRO" in out and "+0.0500" in out
    assert "qasper" in out and "trec" in out


def test_empty_task_list_raises_instead_of_returning_nan_with_a_tiny_p(pb):
    with pytest.raises(ValueError, match="no tasks"):
        pb.macro_paired_bootstrap({}, {}, n_boot=10)
    with pytest.raises(ValueError, match="no tasks"):
        pb.pooled_paired_bootstrap([{}], [{}], n_boot=10)
    with pytest.raises(ValueError, match="no tasks"):
        pb.macro_paired_bootstrap({"A": [1.0]}, {"A": [0.0]}, tasks=[], n_boot=10)


def test_cli_compares_only_the_tasks_both_files_share(pb, tmp_path, capsys):
    a = _write_result(tmp_path / "a.json", "M1", "R1",
                      {"qasper": [0.6, 0.6], "trec": [1.0, 1.0], "lcc": [0.3, 0.3]})
    b = _write_result(tmp_path / "b.json", "M2", "R2", {"qasper": [0.5, 0.5], "trec": [1.0, 1.0]})
    assert pb.main([a, "M1", "R1", b, "M2", "R2", "--n-boot", "50"]) == 0
    out = capsys.readouterr().out
    assert "qasper" in out and "trec" in out and "lcc" not in out


def test_cli_ignores_a_legacy_task_that_is_not_shared(pb, tmp_path, capsys):
    a = _write_result(tmp_path / "a.json", "M1", "R1", {"qasper": [0.6, 0.6], "trec": [1.0, 1.0]})
    b = _write_result(tmp_path / "b.json", "M2", "R2", {"qasper": [0.5, 0.5], "gov_report": None})
    assert pb.main([a, "M1", "R1", b, "M2", "R2", "--n-boot", "50"]) == 0
    assert "qasper" in capsys.readouterr().out


def test_cli_with_no_shared_tasks_says_so(pb, tmp_path):
    a = _write_result(tmp_path / "a.json", "M1", "R1", {"qasper": [0.6]})
    b = _write_result(tmp_path / "b.json", "M2", "R2", {"trec": [0.5]})
    with pytest.raises(ValueError, match="no shared tasks"):
        pb.main([a, "M1", "R1", b, "M2", "R2", "--n-boot", "10"])
