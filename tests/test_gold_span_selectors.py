import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "extension", "code", "experiments"))
transformers = pytest.importorskip("transformers")
probe = pytest.importorskip("probe_gold_span_selectors")


@pytest.fixture(scope="module")
def tok():
    try:
        return transformers.AutoTokenizer.from_pretrained("mistralai/Mistral-7B-Instruct-v0.3", local_files_only=True)
    except Exception:
        pytest.skip("tokenizer not cached")


def test_span_tokens_decode_to_gold_paragraph(tok):
    gold = "The quick brown fox jumps over the lazy dog near the river bank."
    ctx = "Prefix text.\nParagraph 1: unrelated words here.\nParagraph 2: " + gold + "\nParagraph 3: more."
    text = probe.pipeline_context_text(tok, ctx)
    base = text.find(ctx)
    assert base > 0
    cs = ctx.index(gold)
    ids, s, e = probe.span_token_range(tok, text, base + cs, base + cs + len(gold))
    assert ids == tok.encode(text, add_special_tokens=False)
    decoded = tok.decode(ids[s:e]).strip()
    assert "quick brown fox" in decoded and "river bank" in decoded
    assert "unrelated" not in decoded and "more." not in decoded


def test_ranges_to_positions_covers_overlapping_tokens():
    off = [(0, 3), (3, 5), (5, 9), (9, 10)]
    assert probe.ranges_to_positions(off, [(4, 6)]) == [1, 2]
    assert probe.ranges_to_positions(off, [(0, 3), (9, 10)]) == [0, 3]
    assert probe.ranges_to_positions(off, [(10, 12)]) == []


def test_marker_positions_decode_to_gold_marker(tok):
    ctx = "Intro.\nParagraph 1: alpha beta.\nParagraph 2: gamma delta."
    text = probe.pipeline_context_text(tok, ctx)
    base = text.find(ctx)
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    a = base + ctx.index("Paragraph 2:")
    pos = probe.ranges_to_positions(enc["offset_mapping"], [(a, a + len("Paragraph 2:"))])
    dec = tok.decode([enc["input_ids"][i] for i in pos])
    assert "Paragraph" in dec and "2" in dec and "gamma" not in dec and "alpha" not in dec


def test_locate_gold_in_ctx_survives_middle_truncation():
    context = ("Paragraph 1: aaa aaa.\nParagraph 2: bbb bbb.\nParagraph 3: ccc ccc.\n"
               "Paragraph 4: GOLD text here.\nParagraph 5: eee.")
    ctx = "PROMPT " + "Paragraph 1: aaa aaa.\n" + "Paragraph 4: GOLD text here.\nParagraph 5: eee."
    a, b = probe.locate_gold_in_ctx(ctx, context, "Paragraph 4")
    assert ctx[a:b] == " GOLD text here."
    assert probe.locate_gold_in_ctx("PROMPT Paragraph 1: aaa aaa.\nParagraph 5: eee.", context, "Paragraph 4") is None
    assert probe.locate_gold_in_ctx("P Paragraph 4: GOLD te", context, "Paragraph 4") is None
