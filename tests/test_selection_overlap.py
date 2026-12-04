import math

import torch

from common.selection_overlap import topk_mask, overlap_stats, random_jaccard


def test_topk_mask_marks_exactly_k_highest_per_head():
    scores = torch.tensor([[[0.1, 0.9, 0.5, 0.3], [4.0, 1.0, 2.0, 3.0]]])
    m = topk_mask(scores, 2)
    assert m.dtype == torch.bool and m.shape == (2, 4)
    assert m[0].tolist() == [False, True, True, False]
    assert m[1].tolist() == [True, False, False, True]


def test_overlap_identical_sets():
    a = torch.tensor([[True, False, True, False]])
    s = overlap_stats(a, a.clone())
    assert s["jaccard"] == 1.0
    assert s["disagree_frac"] == 0.0
    assert s["frac_a_in_b"] == 1.0


def test_overlap_disjoint_and_partial_averaged_over_heads():
    a = torch.tensor([[True, True, False, False], [True, True, False, False]])
    b = torch.tensor([[False, False, True, True], [True, False, True, False]])
    s = overlap_stats(a, b)
    assert math.isclose(s["jaccard"], (0 + 1 / 3) / 2)
    assert math.isclose(s["disagree_frac"], (1.0 + 0.5) / 2)
    assert math.isclose(s["frac_a_in_b"], (0 + 0.5) / 2)


def test_overlap_unequal_sizes_uses_set_definitions():
    a = torch.tensor([[True, True, True, False]])
    b = torch.tensor([[True, False, False, False]])
    s = overlap_stats(a, b)
    assert math.isclose(s["jaccard"], 1 / 3)
    assert math.isclose(s["frac_a_in_b"], 1 / 3)


def test_random_jaccard_matches_closed_form_and_simulation():
    n, k = 1000, 800
    expect = random_jaccard(k, k, n)
    inter = k * k / n
    assert math.isclose(expect, inter / (2 * k - inter))
    g = torch.Generator().manual_seed(0)
    sims = []
    for _ in range(200):
        a = torch.zeros(n, dtype=torch.bool); a[torch.randperm(n, generator=g)[:k]] = True
        b = torch.zeros(n, dtype=torch.bool); b[torch.randperm(n, generator=g)[:k]] = True
        sims.append(overlap_stats(a[None], b[None])["jaccard"])
    assert abs(sum(sims) / len(sims) - expect) < 0.005
