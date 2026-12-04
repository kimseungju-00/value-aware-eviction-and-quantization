import pytest
import torch
from transformers import QuantizedCache, LlamaConfig

from common.hqq_roundtrip import hqq_roundtrip

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="hqq quantizer moves tensors to CUDA")

B, H, S, D = 1, 8, 640, 128


def _kv(seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    k = torch.randn(B, H, S, D, generator=g, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(B, H, S, D, generator=g, device="cuda", dtype=torch.bfloat16)
    return k, v


@pytest.mark.parametrize("nbits", [2, 4, 8])
def test_matches_what_the_real_cache_returns_at_decode(nbits):
    k, v = _kv()
    cfg = LlamaConfig(num_hidden_layers=1, num_attention_heads=H, num_key_value_heads=H, hidden_size=H * D)
    cache = QuantizedCache(backend="hqq", config=cfg, nbits=nbits, axis_key=1, axis_value=1,
                           q_group_size=64, residual_length=32)
    cache.update(k, v, 0)
    nk, nv = _kv(seed=1)
    keys_seen, values_seen = cache.update(nk[:, :, :1], nv[:, :, :1], 0)
    qk, qv = hqq_roundtrip(k, v, nbits)
    assert torch.equal(keys_seen[:, :, :S], qk)
    assert torch.equal(values_seen[:, :, :S], qv)


def test_shape_dtype_and_error_ordering():
    k, v = _kv()
    errs = []
    for nbits in (2, 4, 8):
        qk, qv = hqq_roundtrip(k, v, nbits)
        assert qk.shape == k.shape and qk.dtype == k.dtype
        errs.append(((qk - k).float().norm() / k.float().norm()).item())
    assert errs[0] > errs[1] > errs[2]
    assert errs[2] < 0.02
