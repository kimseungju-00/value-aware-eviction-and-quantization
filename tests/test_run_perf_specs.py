import importlib.util
import pathlib

import pytest
from kvpress import CriticalKVPress, SnapKVPress

_EXP = pathlib.Path(__file__).resolve().parents[1] / "extension" / "code" / "experiments"


@pytest.fixture(scope="module")
def rpva():
    spec = importlib.util.spec_from_file_location("run_perf_value_aware", _EXP / "run_perf_value_aware.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_paired_suite_rows_and_budgets(rpva):
    specs = rpva.paired_suite_specs(window=32)
    assert [n for n, _, _ in specs] == ["FullKV", "SnapKV", "CriticalKV"]
    b = {n: (f, k) for n, f, k in specs}
    assert b["FullKV"] == (None, [1.0])
    assert b["SnapKV"][1] == b["CriticalKV"][1] == [0.05, 0.10, 0.15, 0.20, 0.30, 0.50]


def test_snapkv_and_criticalkv_share_window_and_budget(rpva):
    b = {n: f for n, f, _ in rpva.paired_suite_specs(window=32)}
    snap, crit = b["SnapKV"](0.10), b["CriticalKV"](0.10)
    assert isinstance(snap, SnapKVPress) and isinstance(crit, CriticalKVPress)
    assert snap.compression_ratio == pytest.approx(0.90) == crit.compression_ratio
    assert crit.press.window_size == snap.window_size == 32
    assert crit.first_stage_ratio == 0.5


def test_quant_isomem_rows(rpva):
    specs = rpva.quant_isomem_ext_specs(window=32)
    assert [(n, k) for n, _, k in specs] == [("CriticalKV", [0.10, 0.20, 0.40])]
    assert isinstance(specs[0][1](0.2), CriticalKVPress)


def test_select_rows(rpva):
    suite = rpva.paired_suite_specs(window=32)
    assert rpva.select_rows(suite, None) == suite
    assert [n for n, _, _ in rpva.select_rows(suite, ["CriticalKV", "FullKV"])] == ["FullKV", "CriticalKV"]
    with pytest.raises(ValueError, match="CritcalKV"):
        rpva.select_rows(suite, ["CritcalKV"])


def test_row_key_rounds(rpva):
    assert rpva.row_key("SnapKV", 0.29) == "SnapKV_29"
    assert rpva.row_key("FullKV", 1.0) == "FullKV"


def test_guard_output_path(rpva, tmp_path):
    existing = tmp_path / "value_aware_m.json"
    existing.write_text("{}")
    with pytest.raises(FileExistsError, match="--overwrite"):
        rpva.guard_output_path(str(existing), partial_mode=True, overwrite=False)
    rpva.guard_output_path(str(existing), partial_mode=True, overwrite=True)
    rpva.guard_output_path(str(tmp_path / "new.json"), partial_mode=True, overwrite=False)


def test_qwen_thinking_is_disabled(rpva):
    assert rpva.thinking_kwargs("Qwen/Qwen3-8B") == {"enable_thinking": False}
    assert rpva.strip_thinking("<think>...</think>ANS") == "ANS"
