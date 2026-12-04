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
from kvpress import CriticalKVPress, SnapKVPress, PyramidKVPress
from kvpress.presses.base_press import BasePress

from common.selection_overlap import topk_mask
from src.eval.evaluator import DATASET2PROMPT
from src.eval.longbench_loader import load_task
from run_perf_value_aware import _split, _truncate, thinking_kwargs
from probe_gold_span_survival import gold_span_char_range

TASK = "passage_retrieval_en"
RHOS = [0.10, 0.20, 0.40, 0.80]
WINDOW = 32
SELECTORS = ("crit", "snap", "pyr")


def pipeline_context_text(tok, ctx: str, enable_thinking: bool = False) -> str:
    if tok.chat_template is None:
        return getattr(tok, "bos_token", "") + ctx
    separator = "#" * (len(ctx) + 10)
    text = tok.apply_chat_template([{"role": "user", "content": ctx + separator}],
                                   add_generation_prompt=True, tokenize=False,
                                   enable_thinking=enable_thinking)
    return text.split(separator)[0]


def span_token_range(tok, text: str, char_start: int, char_end: int):
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    off = enc["offset_mapping"]
    s = next((i for i, (a, b) in enumerate(off) if b > char_start), len(off))
    e = next((i for i, (a, b) in enumerate(off) if a >= char_end), len(off))
    return enc["input_ids"], s, max(e, s)


def locate_gold_in_ctx(ctx: str, context: str, gold_answer: str):
    orig = gold_span_char_range(context, gold_answer)
    if orig is None:
        return None
    body = context[orig[0]:orig[1]]
    marker = context[:orig[0]].rsplit("Paragraph", 1)[-1]
    marker = "Paragraph" + marker
    if ctx.count(marker) != 1:
        return None
    start = ctx.index(marker) + len(marker)
    if ctx[start:start + len(body)] != body:
        return None
    return start, start + len(body)


def ranges_to_positions(offsets, ranges):
    return sorted({i for i, (s, e) in enumerate(offsets) for a, b in ranges if e > a and s < b})


class SpanSurvivalPress(BasePress):

    def __init__(self, groups):
        self.groups = groups
        self.layers = []

    def compress(self, module, hidden_states, keys, values, attentions, kwargs):
        k_len = keys.shape[2]
        snap_scores = SnapKVPress(window_size=WINDOW).score(module, hidden_states, keys, values, attentions, kwargs)
        layer = {}
        for rho in RHOS:
            cr = round(1 - rho, 4)
            n_kept = int(k_len * (1 - cr))
            crit_scores = CriticalKVPress(SnapKVPress(compression_ratio=cr, window_size=WINDOW),
                                          first_stage_ratio=0.5).score(
                module, hidden_states, keys, values, attentions, kwargs)
            n_pyr = PyramidKVPress(compression_ratio=cr, window_size=WINDOW, beta=20).get_layer_budget(module, k_len)
            masks = {"crit": topk_mask(crit_scores, n_kept), "snap": topk_mask(snap_scores, n_kept),
                     "pyr": topk_mask(snap_scores, n_pyr)}
            layer[str(rho)] = {g: {k: float(m[:, idx.to(m.device)].float().mean()) for k, m in masks.items()}
                               for g, idx in self.groups.items()}
        self.layers.append(layer)
        return keys, values


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mistralai/Mistral-7B-Instruct-v0.3")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--max_seq", type=int, default=10000)
    ap.add_argument("--outdir", default=os.path.join(_EXT_CODE, "..", "results", "gold_span_selectors_v3"))
    args = ap.parse_args()
    mname = args.model.split("/")[-1]
    os.makedirs(args.outdir, exist_ok=True)
    path = os.path.join(args.outdir, f"span_{mname}.json")
    if os.path.exists(path):
        raise FileExistsError(path)

    print(f"Loading {args.model}  [GPU={os.environ.get('CUDA_VISIBLE_DEVICES', '?')}]", flush=True)
    pipe = pipeline("kv-press-text-generation", model=args.model, device="cuda",
                    dtype=torch.bfloat16, model_kwargs={"attn_implementation": "flash_attention_2"})
    tok = pipe.tokenizer
    if tok.bos_token is None:
        tok.bos_token = ""
    enable_thinking = bool(thinking_kwargs(args.model).get("enable_thinking", False))
    pre, _ = DATASET2PROMPT[TASK].split("{context}", 1)

    results, n_skip = [], 0
    for i, s in enumerate(load_task(TASK, max_samples=args.n)):
        ctx, q = _truncate(tok, *_split(s, TASK), args.max_seq)
        span = locate_gold_in_ctx(ctx, s["context"], s["answers"][0])
        if span is None:
            results.append(None); n_skip += 1
            continue
        text = pipeline_context_text(tok, ctx, enable_thinking)
        base = text.find(ctx)
        assert base >= 0, "context not found verbatim in templated text"
        enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
        ids, off = enc["input_ids"], enc["offset_mapping"]
        ref = pipe.preprocess(ctx, questions=[q], answer_prefix="", max_context_length=10**9,
                              enable_thinking=enable_thinking)["context_ids"][0].tolist()
        assert ids == ref, "reconstructed context_ids differ from pipeline.preprocess"
        body = (base + span[0], base + span[1])
        markers = [(base + m.start(), base + m.end()) for m in re.finditer(r"Paragraph \d+:", ctx)]
        gold_marker = [r for r in markers if r[1] == body[0]]
        if len(gold_marker) != 1:
            results.append(None); n_skip += 1
            continue
        groups = {"body": ranges_to_positions(off, [body]),
                  "marker": ranges_to_positions(off, gold_marker),
                  "other_markers": ranges_to_positions(off, [r for r in markers if r != gold_marker[0]])}
        if any(len(v) == 0 for v in groups.values()):
            results.append(None); n_skip += 1
            continue
        press = SpanSurvivalPress({g: torch.tensor(v) for g, v in groups.items()})
        ctx_ids = torch.tensor([ids], device=pipe.model.device)
        with torch.no_grad(), press(pipe.model):
            pipe.model.model(input_ids=ctx_ids, past_key_values=DynamicCache())
        torch.cuda.empty_cache()
        L = press.layers
        mean = {r: {g: {k: sum(l[r][g][k] for l in L) / len(L) for k in SELECTORS} for g in groups}
                for r in L[0]}
        results.append({"idx": i, "n_tok": {g: len(v) for g, v in groups.items()}, "ctx_len": len(ids),
                        "survival": mean, "per_layer": L})
        if (i + 1) % 10 == 0:
            m = mean["0.4"]
            print(f"  {i+1}/{args.n}  rho40 marker C/S/P={m['marker']['crit']:.2f}/{m['marker']['snap']:.2f}/"
                  f"{m['marker']['pyr']:.2f}  other C/S/P={m['other_markers']['crit']:.2f}/"
                  f"{m['other_markers']['snap']:.2f}/{m['other_markers']['pyr']:.2f}", flush=True)
        with open(path + ".tmp", "w") as f:
            json.dump({"model": mname, "task": TASK, "rhos": RHOS, "n": args.n, "results": results}, f)
        os.replace(path + ".tmp", path)
    print(f"\nSaved: {path} (skipped {n_skip}/{args.n})")


if __name__ == "__main__":
    main()
