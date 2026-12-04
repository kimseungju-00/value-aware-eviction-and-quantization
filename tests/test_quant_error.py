import pytest
import torch

from value_aware.quant_error import relative_quant_error_in_span


def test_zero_error_when_quantized_equals_original():
    x = torch.randn(2, 7, 8)
    assert relative_quant_error_in_span(x, x.clone(), 2, 5) == pytest.approx(0.0, abs=1e-6)


def test_positive_error_when_quantized_differs():
    torch.manual_seed(0)
    orig = torch.randn(2, 7, 8)
    quant = orig + 0.1 * torch.randn(2, 7, 8)
    err = relative_quant_error_in_span(orig, quant, 2, 5)
    assert err > 0


def test_error_restricted_to_span_ignores_perturbation_outside_it():
    torch.manual_seed(1)
    orig = torch.randn(2, 7, 8)
    quant = orig.clone()
    quant[:, 0, :] += 100.0
    err = relative_quant_error_in_span(orig, quant, 2, 5)
    assert err == pytest.approx(0.0, abs=1e-6)


def test_error_scales_with_perturbation_inside_span():
    torch.manual_seed(2)
    orig = torch.ones(1, 4, 4)
    small = orig.clone()
    small[:, 1, :] += 0.1
    big = orig.clone()
    big[:, 1, :] += 1.0
    err_small = relative_quant_error_in_span(orig, small, 1, 2)
    err_big = relative_quant_error_in_span(orig, big, 1, 2)
    assert err_big > err_small


def test_averages_over_kv_heads():
    torch.manual_seed(3)
    orig = torch.ones(4, 7, 8)
    one_head = orig.clone()
    one_head[0, 2:5, :] += 1.0
    all_heads = orig.clone()
    all_heads[:, 2:5, :] += 1.0
    err_one = relative_quant_error_in_span(orig, one_head, 2, 5)
    err_all = relative_quant_error_in_span(orig, all_heads, 2, 5)
    assert err_one < err_all


def test_empty_span_returns_zero():
    x = torch.randn(2, 7, 8)
    y = x + 1.0
    assert relative_quant_error_in_span(x, y, 3, 3) == 0.0
