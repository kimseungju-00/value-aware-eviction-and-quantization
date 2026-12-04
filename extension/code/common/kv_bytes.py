import torch


def _tensor_bytes(obj):
    if isinstance(obj, torch.Tensor):
        return obj.numel() * obj.element_size()
    if isinstance(obj, dict):
        return sum(_tensor_bytes(v) for v in obj.values())
    if isinstance(obj, (tuple, list)):
        return sum(_tensor_bytes(v) for v in obj)
    return 0


def kv_cache_bytes(cache):
    total = 0
    for layer in cache.layers:
        total += _tensor_bytes(getattr(layer, "keys", None))
        total += _tensor_bytes(getattr(layer, "values", None))
        total += _tensor_bytes(getattr(layer, "_quantized_keys", None))
        total += _tensor_bytes(getattr(layer, "_quantized_values", None))
    return total
