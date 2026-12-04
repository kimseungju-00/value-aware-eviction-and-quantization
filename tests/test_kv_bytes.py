import pytest
import torch
from transformers import DynamicCache, QuantizedCache, LlamaConfig

from common.kv_bytes import kv_cache_bytes

B, H, D = 1, 8, 128


def _cfg(layers):
    return LlamaConfig(num_hidden_layers=layers, num_attention_heads=H, num_key_value_heads=H,
                       hidden_size=H * D)


def _fill(cache, layers, seq, device):
    for i in range(layers):
        k = torch.randn(B, H, seq, D, dtype=torch.bfloat16, device=device)
        v = torch.randn(B, H, seq, D, dtype=torch.bfloat16, device=device)
        cache.update(k, v, i)


def test_dynamic_cache_counts_bf16_keys_and_values_exactly():
    cache = DynamicCache()
    _fill(cache, 3, 100, "cpu")
    assert kv_cache_bytes(cache) == 3 * 2 * B * H * 100 * D * 2


def test_empty_cache_is_zero():
    assert kv_cache_bytes(DynamicCache()) == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="hqq quantizer moves tensors to CUDA")
@pytest.mark.parametrize("nbits", [8, 4, 2])
def test_hqq_cache_payload_scales_with_nbits(nbits):
    seq = 1024
    cache = QuantizedCache(backend="hqq", config=_cfg(2), nbits=nbits, axis_key=1, axis_value=1,
                           q_group_size=64, residual_length=32)
    _fill(cache, 2, seq, "cuda")
    got = kv_cache_bytes(cache)
    bf16 = 2 * 2 * B * H * seq * D * 2
    payload = bf16 * nbits / 16
    assert payload <= got <= payload * 1.25 + 4096
    assert got < bf16


@pytest.mark.skipif(not torch.cuda.is_available(), reason="hqq quantizer moves tensors to CUDA")
def test_hqq_cache_counts_residual_after_decode_step():
    cache = QuantizedCache(backend="hqq", config=_cfg(1), nbits=4, axis_key=1, axis_value=1,
                           q_group_size=64, residual_length=32)
    _fill(cache, 1, 512, "cuda")
    before = kv_cache_bytes(cache)
    _fill(cache, 1, 1, "cuda")
    assert kv_cache_bytes(cache) - before == 2 * B * H * 1 * D * 2
