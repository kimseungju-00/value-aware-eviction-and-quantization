import torch

from common.sampled_decoding import SamplingConfig, select_next_token


def _logits():
    torch.manual_seed(0)
    return torch.randn(50)


def test_temperature_zero_is_argmax():
    lg = _logits()
    cfg = SamplingConfig(temperature=0.0)
    assert select_next_token(lg, cfg, torch.Generator().manual_seed(1)).item() == lg.argmax().item()


def test_top_k_one_is_argmax_even_with_temperature():
    lg = _logits()
    cfg = SamplingConfig(temperature=0.7, top_p=0.8, top_k=1)
    for s in range(20):
        assert select_next_token(lg, cfg, torch.Generator().manual_seed(s)).item() == lg.argmax().item()


def test_sample_stays_in_top_k():
    lg = _logits()
    cfg = SamplingConfig(temperature=1.0, top_p=1.0, top_k=5)
    allowed = set(lg.topk(5).indices.tolist())
    for s in range(200):
        assert select_next_token(lg, cfg, torch.Generator().manual_seed(s)).item() in allowed


def test_top_p_keeps_smallest_nucleus():
    lg = torch.log(torch.tensor([0.5, 0.3, 0.2]))
    cfg = SamplingConfig(temperature=1.0, top_p=0.6, top_k=0)
    seen = {select_next_token(lg, cfg, torch.Generator().manual_seed(s)).item() for s in range(300)}
    assert seen == {0, 1}


def test_seeded_reproducible():
    lg = _logits()
    cfg = SamplingConfig(temperature=0.7, top_p=0.8, top_k=20)
    a = [select_next_token(lg, cfg, torch.Generator().manual_seed(7)).item() for _ in range(5)]
    b = [select_next_token(lg, cfg, torch.Generator().manual_seed(7)).item() for _ in range(5)]
    assert a == b
