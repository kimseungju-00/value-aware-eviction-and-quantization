import importlib
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "extension", "code", "experiments"))
gap = importlib.import_module("exp_thesis_gapfill")
kiv = importlib.import_module("exp_kivi_axis")


def test_rows_on_iso_memory_points_with_both_axes():
    for name, (factory, keep, nbits, key_mode) in kiv.ROWS.items():
        assert {8: 0.20, 4: 0.40, 2: 0.80}[nbits] == keep, name
        assert key_mode in ("token", "channel")
        assert name.endswith("_tok" if key_mode == "token" else "_ch")
    for sel in ("CriticalKV", "PyramidKV"):
        for b in (4, 2):
            assert f"{sel}_hqq{b}_tok" in kiv.ROWS and f"{sel}_hqq{b}_ch" in kiv.ROWS


def test_presses_identical_to_main_runs():
    assert kiv.critical is gap.critical and kiv.pyramid is gap.pyramid
    assert kiv.TASKS == gap.TASKS and kiv.N == gap.N
