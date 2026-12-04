import pytest
import torch

pytest.importorskip("hqq")
if not torch.cuda.is_available():
    pytest.skip("HQQ quantizer needs CUDA", allow_module_level=True)

from common.hqq_roundtrip import hqq_roundtrip, kivi_roundtrip

DEV = "cuda"


def _kv(s=200, d=128, h=2, seed=0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    k = torch.randn(1, h, s, d, generator=g).to(DEV, torch.bfloat16)
    v = torch.randn(1, h, s, d, generator=g).to(DEV, torch.bfloat16)
    return k, v


@pytest.mark.parametrize("nbits", [2, 4, 8])
def test_token_mode_matches_hqq_roundtrip(nbits):
    k, v = _kv()
    qk_ref, qv_ref = hqq_roundtrip(k, v, nbits)
    qk, qv = kivi_roundtrip(k, v, nbits, key_mode="token")
    assert torch.equal(qk, qk_ref) and torch.equal(qv, qv_ref)


@pytest.mark.parametrize("nbits", [2, 4])
def test_channel_mode_keeps_shape_and_value_roundtrip(nbits):
    k, v = _kv(s=203)
    qk, qv = kivi_roundtrip(k, v, nbits, key_mode="channel")
    _, qv_ref = hqq_roundtrip(k, v, nbits)
    assert qk.shape == k.shape and qv.shape == v.shape
    assert torch.equal(qv, qv_ref)


def test_channel_mode_confines_outlier_channel():
    k, v = _kv()
    k[..., 5] *= 50
    others = [c for c in range(k.shape[-1]) if c != 5]

    def err(q):
        return ((q.float() - k.float())[..., others].norm(dim=-1) / k.float()[..., others].norm(dim=-1)).mean()

    tok, _ = kivi_roundtrip(k, v, 2, key_mode="token")
    ch, _ = kivi_roundtrip(k, v, 2, key_mode="channel")
    assert err(ch) < 0.5 * err(tok)
