import argparse
import json
import os
import re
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

TASK = "passage_retrieval_en"
RHOS = [0.10, 0.20]
WINDOW = 32
N = 100


def gold_span_char_range(context: str, gold_answer: str):
    m = re.match(r"Paragraph (\d+)", gold_answer)
    if not m:
        return None
    pnum = m.group(1)
    marker = f"Paragraph {pnum}:"
    if context.count(marker) != 1:
        return None
    start = context.index(marker) + len(marker)
    nxt = re.search(r"\nParagraph \d+:", context[start:])
    end = start + nxt.start() if nxt else len(context)
    return start, end


def char_span_to_token_span(tok, text: str, char_start: int, char_end: int):
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    offsets = enc["offset_mapping"]
    tok_start = next((i for i, (s, e) in enumerate(offsets) if e > char_start), len(offsets))
    tok_end = next((i for i, (s, e) in enumerate(offsets) if s >= char_end), len(offsets))
    return tok_start, max(tok_end, tok_start)


class SurvivalProbePress(CriticalKVPress):

    def __init__(self, press, first_stage_ratio=0.5):
        super().__init__(press, first_stage_ratio=first_stage_ratio)
        self.layer_kept_idx = []

    def compress(self, module, hidden_states, keys, values, attentions, kwargs):
        if self.compression_ratio == 0:
            return keys, values
        scores = self.score(module, hidden_states, keys, values, attentions, kwargs)
        k_len = keys.shape[2]
        n_kept = int(k_len * (1 - self.compression_ratio))
        idx = scores.topk(n_kept, dim=-1).indices
        self.layer_kept_idx.append(idx[0].detach().cpu())
        idx_full = idx.unsqueeze(-1).expand(-1, -1, -1, module.head_dim)
        keys = keys.gather(2, idx_full).contiguous()
        values = values.gather(2, idx_full).contiguous()
        return keys, values


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mistralai/Mistral-7B-Instruct-v0.3")
    ap.add_argument("--n", type=int, default=N)
    ap.add_argument("--max_seq", type=int, default=10000)
    ap.add_argument("--outdir", default=os.path.join(_EXT_CODE, "..", "results", "gold_span_probe"))
    args = ap.parse_args()
    mname = args.model.split("/")[-1]
    os.makedirs(args.outdir, exist_ok=True)
    path = os.path.join(args.outdir, f"gold_span_{mname}.json")

    print(f"Loading {args.model}  [GPU={os.environ.get('CUDA_VISIBLE_DEVICES', '?')}]")
    pipe = pipeline("kv-press-text-generation", model=args.model, device="cuda",
                    torch_dtype=torch.bfloat16,
                    model_kwargs={"attn_implementation": "flash_attention_2"})
    tok = pipe.tokenizer
    hf = pipe.model
    saved_template = tok.chat_template
    if tok.bos_token is None:
        tok.bos_token = ""
    print("Loaded\n")

    def snap(k):
        return SnapKVPress(compression_ratio=round(1 - k, 4), window_size=WINDOW)

    results = []
    n_skipped_no_span = 0
    tok.chat_template = saved_template
    for i, s in enumerate(load_task(TASK, max_samples=args.n)):
        span = gold_span_char_range(s["context"], s["answers"][0])
        if span is None:
            n_skipped_no_span += 1
            results.append(None)
            continue
        char_start, char_end = span
        ctx, q = _truncate(tok, *_split(s, TASK), args.max_seq)
        pre, _ = DATASET2PROMPT[TASK].split("{context}", 1)
        prefix_len = len(pre)
        if char_end + prefix_len > len(ctx):
            n_skipped_no_span += 1
            results.append(None)
            continue
        tok_start, tok_end = char_span_to_token_span(tok, ctx, char_start + prefix_len, char_end + prefix_len)

        msgs = [{"role": "user", "content": ctx + q}]
        ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt")
        if not torch.is_tensor(ids):
            ids = ids["input_ids"]
        ids = ids.to(hf.device)

        sample_result = {"idx": i, "tok_span": [tok_start, tok_end], "seq_len": ids.shape[1]}
        for rho in RHOS:
            press = SurvivalProbePress(snap(rho), first_stage_ratio=0.5)
            with torch.no_grad(), press(hf):
                hf(ids, past_key_values=DynamicCache(), use_cache=True)
            span_len = tok_end - tok_start
            if span_len <= 0 or not press.layer_kept_idx:
                sample_result[f"survival_{round(rho*100)}"] = None
                continue
            frac_per_layer = []
            for layer_idx_tensor in press.layer_kept_idx:
                in_span = (layer_idx_tensor >= tok_start) & (layer_idx_tensor < tok_end)
                frac_per_layer.append(in_span.sum().item() / (span_len * layer_idx_tensor.shape[0]))
            sample_result[f"survival_{round(rho*100)}"] = float(sum(frac_per_layer) / len(frac_per_layer))
            torch.cuda.empty_cache()
        results.append(sample_result)
        if (i + 1) % 10 == 0:
            print(f"  {i+1}/{args.n} done ({n_skipped_no_span} skipped so far)")
        with open(path, "w") as f:
            json.dump({"model": mname, "task": TASK, "n": args.n, "results": results}, f, indent=2)

    print(f"\nSaved: {path}  (skipped {n_skipped_no_span}/{args.n} -- no locatable gold span)")


if __name__ == "__main__":
    main()
