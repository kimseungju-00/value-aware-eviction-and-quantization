from transformers.cache_utils import HQQQuantizedLayer


def hqq_roundtrip(keys, values, nbits, q_group_size=64):
    layer = HQQQuantizedLayer(nbits=nbits, axis_key=1, axis_value=1, q_group_size=q_group_size,
                              residual_length=32)
    layer.update(keys.contiguous(), values.contiguous())
    return layer._dequantize(layer._quantized_keys), layer._dequantize(layer._quantized_values)


def kivi_roundtrip(keys, values, nbits, key_mode="token", q_group_size=64):
    from common.kivi_axis_cache import KiviAxisHQQLayer
    layer = KiviAxisHQQLayer(nbits=nbits, key_mode=key_mode, defer=False, q_group_size=q_group_size,
                             residual_length=32)
    layer.update(keys.contiguous(), values.contiguous())
    return layer._dequantize(layer._quantized_keys), layer._dequantize(layer._quantized_values)
