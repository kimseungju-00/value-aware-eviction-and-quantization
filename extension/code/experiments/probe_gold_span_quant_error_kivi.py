import argparse
import json
import os
import sys

import torch

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

_HERE = os.path.dirname(os.path.abspath(__file__))
_EXT_CODE = os.path.dirname(_HERE)
sys.path.insert(0, _EXT_CODE)

from transformers import pipeline, DynamicCache
from kvpress import SnapKVPress

from src.eval.longbench_loader import load_task
from run_perf_value_aware import _split, _truncate, thinking_kwargs
from probe_gold_span_quant_error_hqq import QuantErrorProbePress, TASK, WINDOW
from common.hqq_roundtrip import kivi_roundtrip


def _q(nbits, mode):
    return lambda k, v: kivi_roundtrip(k, v, nbits, key_mode=mode)


SETTINGS = [(0.40, "hqq4_tok", _q(4, "token")), (0.40, "hqq4_ch", _q(4, "channel")),
            (0.80, "hqq2_tok", _q(2, "token")), (0.80, "hqq2_ch", _q(2, "channel"))]
from probe_gold_span_selectors import pipeline_context_text, locate_gold_in_ctx, ranges_to_positions


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mistralai/Mistral-7B-Instruct-v0.3")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--max_seq", type=int, default=10000)
    ap.add_argument("--outdir", default=os.path.join(_EXT_CODE, "..", "results", "gold_span_quant_error_kivi_v1"))
    args = ap.parse_args()
    mname = args.model.split("/")[-1]
    os.makedirs(args.outdir, exist_ok=True)
    path = os.path.join(args.outdir, f"result_{mname}.json")
    if os.path.exists(path):
        raise FileExistsError(path)

    print(f"Loading {args.model}  [GPU={os.environ.get('CUDA_VISIBLE_DEVICES', '?')}]", flush=True)
    pipe = pipeline("kv-press-text-generation", model=args.model, device="cuda",
                    dtype=torch.bfloat16, model_kwargs={"attn_implementation": "flash_attention_2"})
    tok = pipe.tokenizer
    if tok.bos_token is None:
        tok.bos_token = ""
    enable_thinking = bool(thinking_kwargs(args.model).get("enable_thinking", False))

    def snap(k):
        return SnapKVPress(compression_ratio=round(1 - k, 4), window_size=WINDOW)

    results, n_skip = [], 0
    for i, s in enumerate(load_task(TASK, max_samples=args.n)):
        ctx, q = _truncate(tok, *_split(s, TASK), args.max_seq)
        span = locate_gold_in_ctx(ctx, s["context"], s["answers"][0])
        if span is None:
            results.append(None); n_skip += 1
            continue
        text = pipeline_context_text(tok, ctx, enable_thinking)
        base = text.find(ctx)
        assert base >= 0
        enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
        ids = enc["input_ids"]
        ref = pipe.preprocess(ctx, questions=[q], answer_prefix="", max_context_length=10**9,
                              enable_thinking=enable_thinking)["context_ids"][0].tolist()
        assert ids == ref, "reconstructed context_ids differ from pipeline.preprocess"
        pos = ranges_to_positions(enc["offset_mapping"], [(base + span[0], base + span[1])])
        ts, te = pos[0], pos[-1] + 1
        ctx_ids = torch.tensor([ids], device=pipe.model.device)

        rec = {"idx": i, "tok_span": [ts, te], "ctx_len": len(ids)}
        for rho in sorted({r for r, _, _ in SETTINGS}):
            qs = {name: fn for r, name, fn in SETTINGS if r == rho}
            press = QuantErrorProbePress(snap(rho), ts, te, qs, first_stage_ratio=0.5)
            with torch.no_grad(), press(pipe.model):
                pipe.model.model(input_ids=ctx_ids, past_key_values=DynamicCache())
            torch.cuda.empty_cache()
            rec[f"survival_{round(rho * 100)}"] = float(
                sum(lg["survival"] for lg in press.layer_logs) / len(press.layer_logs))
            for name in qs:
                agg = {}
                for key in ("gold_err_k", "gold_err_v", "rest_err_k", "rest_err_v"):
                    vals = [lg[name][key] for lg in press.layer_logs if lg[name][key] is not None]
                    agg[key] = float(sum(vals) / len(vals)) if vals else None
                rec[name] = agg
        results.append(rec)
        if (i + 1) % 10 == 0:
            print(f"  {i+1}/{args.n}: " + "  ".join(
                f"{name} gold_v={rec[name]['gold_err_v']:.3f}/rest_v={rec[name]['rest_err_v']:.3f}"
                for _, name, _ in SETTINGS if rec[name]["gold_err_v"] is not None), flush=True)
        with open(path + ".tmp", "w") as f:
            json.dump({"model": mname, "task": TASK, "n": args.n,
                       "settings": [[r, name] for r, name, _ in SETTINGS], "results": results}, f)
        os.replace(path + ".tmp", path)
    print(f"\nSaved: {path} (skipped {n_skip}/{args.n})")


if __name__ == "__main__":
    main()
