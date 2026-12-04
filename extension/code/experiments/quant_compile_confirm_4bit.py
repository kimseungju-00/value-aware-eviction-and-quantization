import argparse
import json
import os
import sys
import time

import torch
import torch._dynamo

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

_HERE = os.path.dirname(os.path.abspath(__file__))
_EXT_CODE = os.path.dirname(_HERE)
sys.path.insert(0, _EXT_CODE)

import transformers

transformers.logging.set_verbosity_error()
import logging

logging.getLogger("kvpress").setLevel(logging.ERROR)

from transformers import pipeline, QuantizedCache
from kvpress import CriticalKVPress, SnapKVPress

from common.qwen_fix import assert_answers_are_clean
from run_perf_value_aware import run_task, patch_pipe_for_quantized_cache

TASKS = ["qasper", "hotpotqa", "gov_report", "multi_news", "musique",
        "trec", "lcc", "repobench-p", "passage_count", "passage_retrieval_en"]
RHOS = [40]
WINDOW = 32
N = 100


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mistralai/Mistral-7B-Instruct-v0.3")
    ap.add_argument("--n", type=int, default=N)
    ap.add_argument("--max_seq", type=int, default=10000)
    ap.add_argument("--outdir", default=os.path.join(_EXT_CODE, "..", "results", "quant_compile_4bit_v1"))
    args = ap.parse_args()
    mname = args.model.split("/")[-1]
    os.makedirs(args.outdir, exist_ok=True)
    path = os.path.join(args.outdir, f"value_aware_{mname}.json")
    if os.path.exists(path):
        raise FileExistsError(f"{path} already exists; use a fresh --outdir or remove it first")

    def snap(k):
        return SnapKVPress(compression_ratio=round(1 - k, 4), window_size=WINDOW)

    def critical(k):
        return CriticalKVPress(snap(k), first_stage_ratio=0.5)

    print(f"Loading {args.model}  [GPU={os.environ.get('CUDA_VISIBLE_DEVICES', '?')}]")
    pipe = pipeline("kv-press-text-generation", model=args.model, device="cuda",
                    dtype=torch.bfloat16, model_kwargs={"attn_implementation": "flash_attention_2"})
    tok = pipe.tokenizer
    saved_template = tok.chat_template
    if tok.bos_token is None:
        tok.bos_token = ""
    assert_answers_are_clean(pipe, args.model)
    patch_pipe_for_quantized_cache(pipe)

    torch._dynamo.config.cache_size_limit = 64
    print("Compiling model (dynamic=True)...")
    pipe.model = torch.compile(pipe.model, dynamic=True)
    print("Loaded\n")

    def real_hqq_cache_factory():
        return QuantizedCache(backend="hqq", config=pipe.model.config, nbits=4,
                              axis_key=1, axis_value=1, q_group_size=64, residual_length=32)

    results = {"CriticalKV_REAL_hqq4bit_compile": {}}

    def checkpoint():
        payload = {"model": mname, "window": WINDOW, "n": args.n, "accuracy": results}
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(payload, f, indent=2)
        os.replace(tmp, path)

    for rho in RHOS:
        keep = rho / 100
        rk = f"CriticalKV_REAL_hqq4bit_compile_{rho}"
        results["CriticalKV_REAL_hqq4bit_compile"][rk] = {"keep": keep, "tasks": {}}
        print(f"[{rk}]")
        for task in TASKS:
            t0 = time.time()
            sc, bud, ns, per_sample = run_task(
                pipe, args.model, task, lambda k=keep: critical(k), args.n, args.max_seq, saved_template,
                cache_factory=real_hqq_cache_factory)
            results["CriticalKV_REAL_hqq4bit_compile"][rk]["tasks"][task] = {
                "score": sc, "budget": bud, "n": ns, "sample_scores": per_sample}
            checkpoint()
            print(f"    {task:22s} score={sc:.4f} (n={ns}, {time.time() - t0:.0f}s)")

    print(f"\nSaved: {path}")


if __name__ == "__main__":
    main()
