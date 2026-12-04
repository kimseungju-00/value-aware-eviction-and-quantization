import torch
from transformers import QuantizedCache
from transformers.cache_utils import Cache, HQQQuantizedLayer

CHANNEL = "channel"


class KiviAxisHQQLayer(HQQQuantizedLayer):
    def __init__(self, nbits=4, key_mode="token", defer=False, q_group_size=64, residual_length=32):
        super().__init__(nbits=nbits, axis_key=1, axis_value=1, q_group_size=q_group_size,
                         residual_length=residual_length)
        if key_mode not in ("token", CHANNEL):
            raise ValueError(f"key_mode must be 'token' or 'channel', got {key_mode!r}")
        self.key_mode = key_mode
        self.defer = defer
        if key_mode == CHANNEL:
            self.axis_key = CHANNEL

    def _quantize(self, tensor, axis):
        if axis != CHANNEL:
            return super()._quantize(tensor, axis)
        seq = tensor.shape[-2]
        xt = tensor.transpose(-1, -2)
        pad = (-seq) % self.q_group_size
        if pad:
            xt = torch.cat([xt, xt[..., -1:].expand(*xt.shape[:-1], pad)], dim=-1)
        qtensor, meta = super()._quantize(xt.contiguous(), axis=1)
        meta["kivi_channel_seq"] = seq
        return qtensor, meta

    def _dequantize(self, qtensor):
        q, meta = qtensor
        if meta is None:
            return q
        x = super()._dequantize(qtensor)
        if "kivi_channel_seq" in meta:
            x = x[..., : meta["kivi_channel_seq"]].transpose(-1, -2).contiguous()
        return x

    def is_deferred(self):
        qk = getattr(self, "_quantized_keys", None)
        return qk is not None and qk[1] is None

    def update(self, key_states, value_states, cache_kwargs=None):
        if not self.is_initialized and self.defer:
            self.cumulative_length += key_states.shape[-2]
            self.lazy_initialization(key_states, value_states)
            self._quantized_keys = (key_states.contiguous(), None)
            self._quantized_values = (value_states.contiguous(), None)
            return key_states, value_states
        if self.is_initialized and self.is_deferred():
            self._quantized_keys = self._quantize(self._quantized_keys[0], axis=self.axis_key)
            self._quantized_values = self._quantize(self._quantized_values[0], axis=self.axis_value)
        return super().update(key_states, value_states, cache_kwargs)


class KiviAxisHQQCache(QuantizedCache):

    def __init__(self, config, nbits=4, key_mode="token", defer=False, q_group_size=64, residual_length=32):
        text_config = config.get_text_config(decoder=True)
        layers = [KiviAxisHQQLayer(nbits=nbits, key_mode=key_mode, defer=defer, q_group_size=q_group_size,
                                   residual_length=residual_length)
                  for _ in range(text_config.num_hidden_layers)]
        Cache.__init__(self, layers=layers)
