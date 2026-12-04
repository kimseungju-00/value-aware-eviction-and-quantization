import torch

__all__ = ["fake_quantize_int8_per_channel", "fake_quantize_int8_per_token",
          "fake_quantize_nbit_per_channel", "fake_quantize_nbit_per_token",
          "fake_quantize_tiered_per_channel", "fake_quantize_tiered_per_token"]

_QMAX = 127.0


def fake_quantize_int8_per_channel(x: torch.Tensor, dim: int = -2) -> torch.Tensor:
    scale = x.abs().amax(dim=dim, keepdim=True).clamp(min=1e-8) / _QMAX
    q = torch.clamp(torch.round(x / scale), -_QMAX, _QMAX)
    return (q * scale).to(x.dtype)


def fake_quantize_int8_per_token(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    scale = x.abs().amax(dim=dim, keepdim=True).clamp(min=1e-8) / _QMAX
    q = torch.clamp(torch.round(x / scale), -_QMAX, _QMAX)
    return (q * scale).to(x.dtype)


def _qmax_for(nbits: int) -> float:
    if nbits < 2:
        raise ValueError(f"nbits={nbits} is degenerate under this symmetric scheme (need nbits >= 2)")
    return float(2 ** (nbits - 1) - 1)


def fake_quantize_nbit_per_channel(x: torch.Tensor, nbits: int, dim: int = -2) -> torch.Tensor:
    qmax = _qmax_for(nbits)
    scale = x.abs().amax(dim=dim, keepdim=True).clamp(min=1e-8) / qmax
    q = torch.clamp(torch.round(x / scale), -qmax, qmax)
    return (q * scale).to(x.dtype)


def fake_quantize_nbit_per_token(x: torch.Tensor, nbits: int, dim: int = -1) -> torch.Tensor:
    qmax = _qmax_for(nbits)
    scale = x.abs().amax(dim=dim, keepdim=True).clamp(min=1e-8) / qmax
    q = torch.clamp(torch.round(x / scale), -qmax, qmax)
    return (q * scale).to(x.dtype)


def _tiered(x: torch.Tensor, n_hi: int, nbits_hi: int, nbits_lo: int, quant_fn, quant_dim: int) -> torch.Tensor:
    token_dim = -2
    n_hi = max(0, min(x.shape[token_dim], n_hi))
    hi = x.narrow(token_dim, 0, n_hi)
    lo = x.narrow(token_dim, n_hi, x.shape[token_dim] - n_hi)
    hi_q = quant_fn(hi, nbits=nbits_hi, dim=quant_dim) if n_hi > 0 else hi
    lo_q = quant_fn(lo, nbits=nbits_lo, dim=quant_dim) if lo.shape[token_dim] > 0 else lo
    return torch.cat([hi_q, lo_q], dim=token_dim)


def fake_quantize_tiered_per_channel(x: torch.Tensor, n_hi: int, nbits_hi: int, nbits_lo: int) -> torch.Tensor:
    return _tiered(x, n_hi, nbits_hi, nbits_lo, fake_quantize_nbit_per_channel, quant_dim=-2)


def fake_quantize_tiered_per_token(x: torch.Tensor, n_hi: int, nbits_hi: int, nbits_lo: int) -> torch.Tensor:
    return _tiered(x, n_hi, nbits_hi, nbits_lo, fake_quantize_nbit_per_token, quant_dim=-1)
