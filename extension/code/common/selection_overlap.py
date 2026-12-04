import torch


def topk_mask(scores: torch.Tensor, k: int) -> torch.Tensor:
    s = scores[0]
    mask = torch.zeros_like(s, dtype=torch.bool)
    mask.scatter_(-1, s.topk(k, dim=-1).indices, True)
    return mask


def overlap_stats(a: torch.Tensor, b: torch.Tensor) -> dict:
    a, b = a.bool(), b.bool()
    inter = (a & b).sum(-1).double()
    union = (a | b).sum(-1).double()
    xor = (a ^ b).sum(-1).double()
    size_a = a.sum(-1).double()
    k_len = a.shape[-1]
    return {
        "jaccard": float((inter / union.clamp(min=1)).mean()),
        "disagree_frac": float((xor / k_len).mean()),
        "frac_a_in_b": float((inter / size_a.clamp(min=1)).mean()),
    }


def random_jaccard(k_a: int, k_b: int, n: int) -> float:
    inter = k_a * k_b / n
    return inter / (k_a + k_b - inter)
