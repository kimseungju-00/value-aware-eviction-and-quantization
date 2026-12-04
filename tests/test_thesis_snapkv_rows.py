import importlib
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "extension", "code", "experiments"))
gap = importlib.import_module("exp_thesis_gapfill")


def test_snap_rows_on_iso_memory_points():
    assert gap.ROWS["SnapKV_bf16"][1:] == (0.10, None)
    assert gap.ROWS["SnapKV_hqq8bit"][1:] == (0.20, 8)
    assert gap.ROWS["SnapKV_hqq4bit"][1:] == (0.40, 4)
    assert gap.ROWS["SnapKV_hqq2bit"][1:] == gap.ROWS["CriticalKV_hqq2bit"][1:]


def test_snap_matches_criticalkv_first_stage_scorer():
    for k in (0.1, 0.2, 0.4, 0.8):
        s, c = gap.snap(k), gap.critical(k).press
        assert type(s) is type(c)
        assert (s.compression_ratio, s.window_size, s.kernel_size) == \
               (c.compression_ratio, c.window_size, c.kernel_size)
