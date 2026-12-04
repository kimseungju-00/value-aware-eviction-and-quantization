import pytest
import torch

from value_aware.quantize import (
    fake_quantize_int8_per_channel, fake_quantize_int8_per_token,
    fake_quantize_nbit_per_channel, fake_quantize_nbit_per_token,
    fake_quantize_tiered_per_channel, fake_quantize_tiered_per_token,
)


@pytest.mark.parametrize("fn,dim", [
    (fake_quantize_int8_per_channel, -2),
    (fake_quantize_int8_per_token, -1),
])
def test_preserves_shape_and_dtype(fn, dim):
    x = torch.randn(3, 5, 8, dtype=torch.float32)
    out = fn(x, dim=dim)
    assert out.shape == x.shape
    assert out.dtype == x.dtype


@pytest.mark.parametrize("fn,dim", [
    (fake_quantize_int8_per_channel, -2),
    (fake_quantize_int8_per_token, -1),
])
def test_zero_input_stays_zero_no_nan(fn, dim):
    x = torch.zeros(2, 4, 6)
    out = fn(x, dim=dim)
    assert torch.equal(out, x)
    assert not torch.isnan(out).any()


@pytest.mark.parametrize("fn,dim", [
    (fake_quantize_int8_per_channel, -2),
    (fake_quantize_int8_per_token, -1),
])
def test_error_is_small_relative_to_signal(fn, dim):
    torch.manual_seed(0)
    x = torch.randn(4, 6, 8)
    out = fn(x, dim=dim)
    rel_err = (out - x).abs().mean() / x.abs().mean()
    assert rel_err < 0.01


@pytest.mark.parametrize("fn,dim", [
    (fake_quantize_int8_per_channel, -2),
    (fake_quantize_int8_per_token, -1),
])
def test_output_is_actually_discretized_to_integer_levels(fn, dim):
    torch.manual_seed(3)
    x = torch.randn(3, 5, 8)
    out = fn(x, dim=dim)
    scale = x.abs().amax(dim=dim, keepdim=True).clamp(min=1e-8) / 127.0
    levels = out / scale
    assert torch.allclose(levels, levels.round(), atol=1e-3)


@pytest.mark.parametrize("fn,dim", [
    (fake_quantize_int8_per_channel, -2),
    (fake_quantize_int8_per_token, -1),
])
def test_idempotent_after_first_quantization(fn, dim):
    torch.manual_seed(1)
    x = torch.randn(3, 5, 8)
    once = fn(x, dim=dim)
    twice = fn(once, dim=dim)
    assert torch.equal(once, twice)


@pytest.mark.parametrize("fn,dim", [
    (fake_quantize_int8_per_channel, -2),
    (fake_quantize_int8_per_token, -1),
])
def test_sign_is_preserved_elementwise(fn, dim):
    torch.manual_seed(2)
    x = torch.randn(3, 5, 8)
    out = fn(x, dim=dim)
    same_sign = (torch.sign(out) == torch.sign(x)) | (x == 0) | (out == 0)
    assert same_sign.all()


def test_per_channel_scale_is_shared_across_the_quantized_axis():
    x = torch.ones(1, 6, 2)
    x[:, :, 0] = 100.0
    x[:, :, 1] = 0.3
    out = fake_quantize_int8_per_channel(x, dim=-2)
    rel_err = (out[:, :, 1] - 0.3).abs().mean() / 0.3
    assert rel_err < 0.01


def test_per_token_scale_is_shared_across_the_quantized_axis():
    x = torch.ones(1, 2, 6)
    x[:, 0, :] = 100.0
    x[:, 1, :] = 0.3
    out = fake_quantize_int8_per_token(x, dim=-1)
    rel_err = (out[:, 1, :] - 0.3).abs().mean() / 0.3
    assert rel_err < 0.01


@pytest.mark.parametrize("fn,plain_fn,dim", [
    (fake_quantize_nbit_per_channel, fake_quantize_int8_per_channel, -2),
    (fake_quantize_nbit_per_token, fake_quantize_int8_per_token, -1),
])
def test_nbit8_matches_the_fixed_int8_function_exactly(fn, plain_fn, dim):
    torch.manual_seed(4)
    x = torch.randn(3, 5, 8)
    assert torch.equal(fn(x, nbits=8, dim=dim), plain_fn(x, dim=dim))


@pytest.mark.parametrize("fn,dim", [
    (fake_quantize_nbit_per_channel, -2),
    (fake_quantize_nbit_per_token, -1),
])
def test_nbit_preserves_shape_and_dtype(fn, dim):
    x = torch.randn(3, 5, 8, dtype=torch.float32)
    out = fn(x, nbits=4, dim=dim)
    assert out.shape == x.shape
    assert out.dtype == x.dtype


@pytest.mark.parametrize("fn,dim", [
    (fake_quantize_nbit_per_channel, -2),
    (fake_quantize_nbit_per_token, -1),
])
def test_nbit_lower_bitwidth_has_larger_or_equal_error(fn, dim):
    torch.manual_seed(5)
    x = torch.randn(4, 6, 8)
    err = {}
    for nbits in (2, 3, 4, 8):
        out = fn(x, nbits=nbits, dim=dim)
        err[nbits] = (out - x).abs().mean().item()
    assert err[2] >= err[3] >= err[4] >= err[8]


@pytest.mark.parametrize("fn,dim", [
    (fake_quantize_nbit_per_channel, -2),
    (fake_quantize_nbit_per_token, -1),
])
def test_nbit_one_is_rejected(fn, dim):
    x = torch.randn(2, 3, 4)
    with pytest.raises(ValueError):
        fn(x, nbits=1, dim=dim)


def test_tiered_per_channel_hi_slice_matches_plain_quantize_of_that_slice():
    torch.manual_seed(6)
    x = torch.randn(2, 7, 8)
    n_hi = 3
    out = fake_quantize_tiered_per_channel(x, n_hi, nbits_hi=4, nbits_lo=2)
    expected_hi = fake_quantize_nbit_per_channel(x[:, :n_hi, :], nbits=4, dim=-2)
    assert torch.equal(out[:, :n_hi, :], expected_hi)


def test_tiered_per_channel_lo_slice_matches_plain_quantize_of_that_slice():
    torch.manual_seed(6)
    x = torch.randn(2, 7, 8)
    n_hi = 3
    out = fake_quantize_tiered_per_channel(x, n_hi, nbits_hi=4, nbits_lo=2)
    expected_lo = fake_quantize_nbit_per_channel(x[:, n_hi:, :], nbits=2, dim=-2)
    assert torch.equal(out[:, n_hi:, :], expected_lo)


def test_tiered_per_channel_all_hi_equals_plain_hi_quantize():
    torch.manual_seed(7)
    x = torch.randn(2, 5, 8)
    out = fake_quantize_tiered_per_channel(x, n_hi=5, nbits_hi=4, nbits_lo=2)
    assert torch.equal(out, fake_quantize_nbit_per_channel(x, nbits=4, dim=-2))


def test_tiered_per_channel_all_lo_equals_plain_lo_quantize():
    torch.manual_seed(7)
    x = torch.randn(2, 5, 8)
    out = fake_quantize_tiered_per_channel(x, n_hi=0, nbits_hi=4, nbits_lo=2)
    assert torch.equal(out, fake_quantize_nbit_per_channel(x, nbits=2, dim=-2))


def test_tiered_per_channel_preserves_shape():
    x = torch.randn(2, 7, 8)
    out = fake_quantize_tiered_per_channel(x, n_hi=3, nbits_hi=4, nbits_lo=2)
    assert out.shape == x.shape


def test_tiered_per_token_hi_slice_matches_plain_quantize_of_that_slice():
    torch.manual_seed(8)
    x = torch.randn(2, 7, 8)
    n_hi = 3
    out = fake_quantize_tiered_per_token(x, n_hi, nbits_hi=4, nbits_lo=2)
    expected_hi = fake_quantize_nbit_per_token(x[:, :n_hi, :], nbits=4, dim=-1)
    assert torch.equal(out[:, :n_hi, :], expected_hi)


def test_tiered_per_token_lo_slice_matches_plain_quantize_of_that_slice():
    torch.manual_seed(8)
    x = torch.randn(2, 7, 8)
    n_hi = 3
    out = fake_quantize_tiered_per_token(x, n_hi, nbits_hi=4, nbits_lo=2)
    expected_lo = fake_quantize_nbit_per_token(x[:, n_hi:, :], nbits=2, dim=-1)
    assert torch.equal(out[:, n_hi:, :], expected_lo)


def test_tiered_per_token_all_hi_equals_plain_hi_quantize():
    torch.manual_seed(9)
    x = torch.randn(2, 5, 8)
    out = fake_quantize_tiered_per_token(x, n_hi=5, nbits_hi=4, nbits_lo=2)
    assert torch.equal(out, fake_quantize_nbit_per_token(x, nbits=4, dim=-1))


def test_tiered_per_token_all_lo_equals_plain_lo_quantize():
    torch.manual_seed(9)
    x = torch.randn(2, 5, 8)
    out = fake_quantize_tiered_per_token(x, n_hi=0, nbits_hi=4, nbits_lo=2)
    assert torch.equal(out, fake_quantize_nbit_per_token(x, nbits=2, dim=-1))


def test_tiered_per_token_preserves_shape():
    x = torch.randn(2, 7, 8)
    out = fake_quantize_tiered_per_token(x, n_hi=3, nbits_hi=4, nbits_lo=2)
    assert out.shape == x.shape
