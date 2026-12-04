import pytest
import torch

pytest.importorskip("hqq")
if not torch.cuda.is_available():
    pytest.skip("HQQ quantizer needs CUDA", allow_module_level=True)

from transformers import QuantizedCache
from transformers.cache_utils import HQQQuantizedLayer

from common.kivi_axis_cache import KiviAxisHQQLayer, KiviAxisHQQCache

DEV = "cuda"


def _kv(s=200, d=128, h=2, seed=0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    k = torch.randn(1, h, s, d, generator=g).to(DEV, torch.bfloat16)
    v = torch.randn(1, h, s, d, generator=g).to(DEV, torch.bfloat16)
    return k, v


def _roundtrip(layer, k, v):
    layer.update(k.clone(), v.clone())
    return layer._dequantize(layer._quantized_keys), layer._dequantize(layer._quantized_values)


def test_channel_mode_groups_along_tokens():
    k, v = _kv(s=256)
    k[..., 5] *= 50
    dk, _ = _roundtrip(KiviAxisHQQLayer(nbits=4, key_mode="channel", defer=False), k, v)
    err = (dk.float() - k.float()).abs()
    others = err[..., [i for i in range(64) if i != 5]].mean().item()
    far = err[..., 64:].mean().item()
    assert others < 1.5 * far, (others, far)

    dk_tok, _ = _roundtrip(KiviAxisHQQLayer(nbits=4, key_mode="token", defer=False), k, v)
    err_tok = (dk_tok.float() - k.float()).abs()
    assert err_tok[..., [i for i in range(64) if i != 5]].mean().item() > 3 * err_tok[..., 64:].mean().item()


@pytest.mark.parametrize("s", [200, 256, 33])
def test_channel_mode_shape_and_error(s):
    k, v = _kv(s=s)
    dk, dv = _roundtrip(KiviAxisHQQLayer(nbits=2, key_mode="channel", defer=False), k, v)
    assert dk.shape == k.shape and dv.shape == v.shape
    assert dk.dtype == k.dtype
    rel = ((dk.float() - k.float()).norm(dim=-1) / k.float().norm(dim=-1)).mean().item()
    assert 0.0 < rel < 1.0


def test_token_mode_matches_stock_layer():
    k, v = _kv()
    stock = HQQQuantizedLayer(nbits=4, axis_key=1, axis_value=1, q_group_size=64, residual_length=32)
    sk, sv = _roundtrip(stock, k, v)
    ok, ov = _roundtrip(KiviAxisHQQLayer(nbits=4, key_mode="token", defer=False), k, v)
    assert torch.equal(sk, ok) and torch.equal(sv, ov)


def test_values_stay_per_token_in_channel_mode():
    k, v = _kv()
    stock = HQQQuantizedLayer(nbits=4, axis_key=1, axis_value=1, q_group_size=64, residual_length=32)
    _, sv = _roundtrip(stock, k, v)
    _, ov = _roundtrip(KiviAxisHQQLayer(nbits=4, key_mode="channel", defer=False), k, v)
    assert torch.equal(sv, ov)


@pytest.mark.parametrize("mode", ["token", "channel"])
def test_defer_keeps_prefill_full_precision_then_quantizes_once(mode):
    k, v = _kv(s=300)
    layer = KiviAxisHQQLayer(nbits=2, key_mode=mode, defer=True)
    layer.update(k.clone(), v.clone())
    rk, rv = layer._dequantize(layer._quantized_keys), layer._dequantize(layer._quantized_values)
    assert torch.equal(rk, k) and torch.equal(rv, v)
    assert layer.is_deferred()
    keep = torch.arange(0, 300, 2, device=DEV)
    ck, cv = k[:, :, keep].contiguous(), v[:, :, keep].contiguous()
    layer._quantized_keys = layer._quantize(ck, axis=layer.axis_key)
    layer._quantized_values = layer._quantize(cv, axis=layer.axis_value)
    assert not layer.is_deferred()
    ref = KiviAxisHQQLayer(nbits=2, key_mode=mode, defer=False)
    rk2, rv2 = _roundtrip(ref, ck, cv)
    assert torch.equal(layer._dequantize(layer._quantized_keys), rk2)
    assert torch.equal(layer._dequantize(layer._quantized_values), rv2)


def test_decode_path_quantizes_leftover_raw_and_appends():
    k, v = _kv(s=100)
    layer = KiviAxisHQQLayer(nbits=4, key_mode="channel", defer=True)
    layer.update(k.clone(), v.clone())
    for t in range(40):
        nk, nv = _kv(s=1, seed=100 + t)
        outk, outv = layer.update(nk, nv)
        assert outk.shape[-2] == 100 + t + 1 and outv.shape[-2] == 100 + t + 1
    assert not layer.is_deferred()
    assert layer.get_seq_length() == 140


def test_cache_is_a_quantized_cache_with_all_layers():
    class Cfg:
        num_hidden_layers = 3

        def get_text_config(self, decoder=True):
            return self

    cache = KiviAxisHQQCache(Cfg(), nbits=4, key_mode="channel", defer=True)
    assert isinstance(cache, QuantizedCache)
    assert len(cache.layers) == 3
    assert all(isinstance(layer, KiviAxisHQQLayer) for layer in cache.layers)
    assert all(layer.key_mode == "channel" and layer.defer for layer in cache.layers)
