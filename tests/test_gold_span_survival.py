import importlib.util
import pathlib
import sys

import pytest

_EXP = pathlib.Path(__file__).resolve().parents[1] / "extension" / "code" / "experiments"


@pytest.fixture(scope="module")
def probe():
    if str(_EXP) not in sys.path:
        sys.path.insert(0, str(_EXP))
    spec = importlib.util.spec_from_file_location("probe_gold_span_survival", _EXP / "probe_gold_span_survival.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_extracts_the_named_paragraphs_own_text(probe):
    ctx = "Paragraph 1: alpha content here.\nParagraph 2: beta content here.\nParagraph 3: gamma."
    start, end = probe.gold_span_char_range(ctx, "Paragraph 2")
    assert ctx[start:end] == " beta content here."


def test_last_paragraph_span_runs_to_end_of_context(probe):
    ctx = "Paragraph 1: alpha.\nParagraph 2: the last one, no trailing marker."
    start, end = probe.gold_span_char_range(ctx, "Paragraph 2")
    assert end == len(ctx)
    assert ctx[start:end] == " the last one, no trailing marker."


def test_returns_none_when_answer_has_no_paragraph_number(probe):
    assert probe.gold_span_char_range("Paragraph 1: x.", "not a paragraph answer") is None


def test_returns_none_when_marker_appears_zero_or_multiple_times(probe):
    assert probe.gold_span_char_range("Paragraph 1: x.\nParagraph 2: y.", "Paragraph 5") is None
    dup = "Paragraph 1: x.\nParagraph 1: x again.\nParagraph 2: y."
    assert probe.gold_span_char_range(dup, "Paragraph 1") is None


def test_matches_multi_digit_paragraph_numbers(probe):
    ctx = "Paragraph 9: nine.\nParagraph 10: ten's content.\nParagraph 11: eleven."
    start, end = probe.gold_span_char_range(ctx, "Paragraph 10")
    assert ctx[start:end] == " ten's content."
