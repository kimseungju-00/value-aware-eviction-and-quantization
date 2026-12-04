import torch

__all__ = ["relative_quant_error_in_span"]


def relative_quant_error_in_span(original: torch.Tensor, quantized: torch.Tensor,
                                 tok_start: int, tok_end: int, token_dim: int = -2) -> float:
    span_len = tok_end - tok_start
    if span_len <= 0:
        return 0.0
    orig_span = original.narrow(token_dim, tok_start, span_len)
    quant_span = quantized.narrow(token_dim, tok_start, span_len)
    err = (quant_span - orig_span).norm(dim=-1)
    norm = orig_span.norm(dim=-1).clamp(min=1e-8)
    return (err / norm).mean().item()
