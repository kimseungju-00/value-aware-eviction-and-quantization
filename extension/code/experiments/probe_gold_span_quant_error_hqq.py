import argparse
import json
import os
import sys

import torch

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

_HERE = os.path.dirname(os.path.abspath(__file__))
_EXT_CODE = os.path.dirname(_HERE)
sys.path.insert(0, _EXT_CODE)

import transformers

transformers.logging.set_verbosity_error()
import logging

logging.getLogger("kvpress").setLevel(logging.ERROR)

from transformers import pipeline, DynamicCache
from kvpress import CriticalKVPress, SnapKVPress

from src.eval.evaluator import DATASET2PROMPT
from src.eval.longbench_loader import load_task
from run_perf_value_aware import _split, _truncate
from probe_gold_span_survival import gold_span_char_range, char_span_to_token_span
from value_aware.quant_error import relative_quant_error_in_span
from value_aware.quantize import fake_quantize_nbit_per_channel, fake_quantize_nbit_per_token
from common.hqq_roundtrip import hqq_roundtrip

TASK = "passage_retrieval_en"
WINDOW = 32
N = 50


def _real(nbits):
    return lambda k, v: hqq_roundtrip(k, v, nbits)


def _sim2(k, v):
    return fake_quantize_nbit_per_channel(k, nbits=2, dim=-2), fake_quantize_nbit_per_token(v, nbits=2, dim=-1)


SETTINGS = [(0.20, "hqq8", _real(8)), (0.40, "hqq4", _real(4)), (0.80, "hqq2", _real(2)), (0.80, "sim2", _sim2)]


class QuantErrorProbePress(CriticalKVPress):

    def __init__(self, press, tok_start, tok_end, quantizers, first_stage_ratio=0.5):
        super().__init__(press, first_stage_ratio=first_stage_ratio)
        self.tok_start = tok_start
        self.tok_end = tok_end
        self.quantizers = quantizers
        self.layer_logs = []

    def compress(self, module, hidden_states, keys, values, attentions, kwargs):
        if self.compression_ratio == 0:
            return keys, values
        scores = self.score(module, hidden_states, keys, values, attentions, kwargs)
        k_len = keys.shape[2]
        n_kept = int(k_len * (1 - self.compression_ratio))
        idx = scores.topk(n_kept, dim=-1, sorted=True).indices
        idx_full = idx.unsqueeze(-1).expand(-1, -1, -1, module.head_dim)
        kept_keys = keys.gather(2, idx_full).contiguous()
        kept_values = values.gather(2, idx_full).contiguous()
        in_span = (idx[0] >= self.tok_start) & (idx[0] < self.tok_end)
        span_len = self.tok_end - self.tok_start
        log = {"survival": float(in_span.sum(dim=-1).float().mean().item() / span_len)}

        def rel(q, x):
            return (q.float() - x.float()).norm(dim=-1) / x.float().norm(dim=-1).clamp(min=1e-8)

        for name, qfn in self.quantizers.items():
            qk, qv = qfn(kept_keys, kept_values)
            ek, ev = rel(qk[0], kept_keys[0]), rel(qv[0], kept_values[0])
            g, r = in_span, ~in_span
            log[name] = {
                "gold_err_k": float(ek[g].mean()) if g.any() else None,
                "gold_err_v": float(ev[g].mean()) if g.any() else None,
                "rest_err_k": float(ek[r].mean()) if r.any() else None,
                "rest_err_v": float(ev[r].mean()) if r.any() else None,
            }
        self.layer_logs.append(log)
        return kept_keys, kept_values


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mistralai/Mistral-7B-Instruct-v0.3")
    ap.add_argument("--n", type=int, default=N)
    ap.add_argument("--start", type=int, default=0, help="skip samples before this index (to split across GPUs)")
    ap.add_argument("--tag", default="", help="output filename suffix for a split run")
    ap.add_argument("--max_seq", type=int, default=10000)
    ap.add_argument("--outdir", default=os.path.join(_EXT_CODE, "..", "results", "gold_span_quant_error_hqq_v1"))
    args = ap.parse_args()
    mname = args.model.split("/")[-1]
    os.makedirs(args.outdir, exist_ok=True)
    path = os.path.join(args.outdir, f"result_{mname}{args.tag}.json")

    print(f"Loading {args.model}  [GPU={os.environ.get('CUDA_VISIBLE_DEVICES', '?')}]")
    pipe = pipeline("kv-press-text-generation", model=args.model, device="cuda",
                    dtype=torch.bfloat16, model_kwargs={"attn_implementation": "flash_attention_2"})
    tok = pipe.tokenizer
    hf = pipe.model
    saved_template = tok.chat_template
    if tok.bos_token is None:
        tok.bos_token = ""
    print("Loaded\n")

    def snap(k):
        return SnapKVPress(compression_ratio=round(1 - k, 4), window_size=WINDOW)

    results = []
    n_skipped = 0
    tok.chat_template = saved_template
    for i, s in enumerate(load_task(TASK, max_samples=args.n)):
        if i < args.start:
            continue
        span = gold_span_char_range(s["context"], s["answers"][0])
        if span is None:
            n_skipped += 1
            results.append(None)
            continue
        char_start, char_end = span
        ctx, q = _truncate(tok, *_split(s, TASK), args.max_seq)
        pre, _ = DATASET2PROMPT[TASK].split("{context}", 1)
        prefix_len = len(pre)
        if char_end + prefix_len > len(ctx):
            n_skipped += 1
            results.append(None)
            continue
        tok_start, tok_end = char_span_to_token_span(tok, ctx, char_start + prefix_len, char_end + prefix_len)
        if tok_end <= tok_start:
            n_skipped += 1
            results.append(None)
            continue

        msgs = [{"role": "user", "content": ctx + q}]
        tkw = {"enable_thinking": False} if "qwen3" in args.model.lower() else {}
        ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", **tkw)
        if not torch.is_tensor(ids):
            ids = ids["input_ids"]
        ids = ids.to(hf.device)

        sample_result = {"idx": i, "tok_span": [tok_start, tok_end], "seq_len": ids.shape[1]}
        for rho in sorted({r for r, _, _ in SETTINGS}):
            qs = {name: fn for r, name, fn in SETTINGS if r == rho}
            press = QuantErrorProbePress(snap(rho), tok_start, tok_end, qs, first_stage_ratio=0.5)
            with torch.no_grad(), press(hf):
                hf(ids, past_key_values=DynamicCache(), use_cache=True)
            torch.cuda.empty_cache()
            sample_result[f"survival_{round(rho * 100)}"] = float(
                sum(lg["survival"] for lg in press.layer_logs) / len(press.layer_logs))
            for name in qs:
                agg = {}
                for key in ("gold_err_k", "gold_err_v", "rest_err_k", "rest_err_v"):
                    vals = [lg[name][key] for lg in press.layer_logs if lg[name][key] is not None]
                    agg[key] = float(sum(vals) / len(vals)) if vals else None
                sample_result[name] = agg
        results.append(sample_result)
        print(f"  {i+1}/{args.n}: " + "  ".join(
            f"{name} gold_v={sample_result[name]['gold_err_v']:.3f}" for _, name, _ in SETTINGS
            if sample_result[name]["gold_err_v"] is not None), flush=True)
        with open(path, "w") as f:
            json.dump({"model": mname, "task": TASK, "n": args.n,
                       "settings": [[r, name] for r, name, _ in SETTINGS], "results": results}, f, indent=2)

    print(f"\nSaved: {path}  (skipped {n_skipped}/{args.n})")


if __name__ == "__main__":
    main()
