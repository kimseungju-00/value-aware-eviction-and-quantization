import argparse
import json
import os
import sys
import time

import torch

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

_HERE = os.path.dirname(os.path.abspath(__file__))
_EXT_CODE = os.path.dirname(_HERE)
sys.path.insert(0, _EXT_CODE)

import transformers

transformers.logging.set_verbosity_error()
import logging

logging.getLogger("kvpress").setLevel(logging.ERROR)

from transformers import pipeline, QuantizedCache
from kvpress import CriticalKVPress, SnapKVPress, PyramidKVPress

from common.qwen_fix import assert_answers_are_clean
from run_perf_value_aware import run_task, patch_pipe_for_quantized_cache

TASKS = ["qasper", "hotpotqa", "gov_report", "multi_news", "musique",
        "trec", "lcc", "repobench-p", "passage_count", "passage_retrieval_en"]
WINDOW = 32
N = 100


def pyramid(k):
    return PyramidKVPress(compression_ratio=round(1 - k, 4), window_size=WINDOW, beta=20)


def snap(k):
    return SnapKVPress(compression_ratio=round(1 - k, 4), window_size=WINDOW)


def critical(k):
    return CriticalKVPress(SnapKVPress(compression_ratio=round(1 - k, 4), window_size=WINDOW),
                           first_stage_ratio=0.5)


ROWS = {
    "CriticalKV_hqq2bit": (critical, 0.80, 2),
    "PyramidKV_hqq2bit": (pyramid, 0.80, 2),
    "FullKV": (None, 1.0, None),
    "SnapKV_bf16": (snap, 0.10, None),
    "SnapKV_hqq8bit": (snap, 0.20, 8),
    "SnapKV_hqq4bit": (snap, 0.40, 4),
    "SnapKV_hqq2bit": (snap, 0.80, 2),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mistralai/Mistral-7B-Instruct-v0.3")
    ap.add_argument("--rows", required=True, help="comma-separated subset of " + ",".join(ROWS))
    ap.add_argument("--tag", required=True)
    ap.add_argument("--n", type=int, default=N)
    ap.add_argument("--max_seq", type=int, default=10000)
    ap.add_argument("--outdir", default=os.path.join(_EXT_CODE, "..", "results", "thesis_gapfill_v1"))
    args = ap.parse_args()
    rows = args.rows.split(",")
    unknown = [r for r in rows if r not in ROWS]
    if unknown:
        raise ValueError(f"unknown rows {unknown}; choose from {list(ROWS)}")
    mname = args.model.split("/")[-1]
    os.makedirs(args.outdir, exist_ok=True)
    path = os.path.join(args.outdir, f"value_aware_{mname}_{args.tag}.json")
    if os.path.exists(path):
        raise FileExistsError(f"{path} already exists; use a fresh --tag/--outdir or remove it first")

    print(f"Loading {args.model}  [GPU={os.environ.get('CUDA_VISIBLE_DEVICES', '?')}]  rows={rows}")
    pipe = pipeline("kv-press-text-generation", model=args.model, device="cuda",
                    dtype=torch.bfloat16, model_kwargs={"attn_implementation": "flash_attention_2"})
    tok = pipe.tokenizer
    saved_template = tok.chat_template
    if tok.bos_token is None:
        tok.bos_token = ""
    assert_answers_are_clean(pipe, args.model)
    patch_pipe_for_quantized_cache(pipe)
    print("Loaded\n", flush=True)

    def hqq_cache_factory(nbits):
        def factory():
            return QuantizedCache(backend="hqq", config=pipe.model.config, nbits=nbits,
                                  axis_key=1, axis_value=1, q_group_size=64, residual_length=32)
        return factory

    results = {}

    def checkpoint():
        payload = {"model": mname, "window": WINDOW, "n": args.n, "accuracy": results}
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(payload, f, indent=2)
        os.replace(tmp, path)

    for name in rows:
        press_factory, keep, nbits = ROWS[name]
        make_press = None if press_factory is None else (lambda pf=press_factory, k=keep: pf(k))
        cache_factory = None if nbits is None else hqq_cache_factory(nbits)
        results[name] = {"keep": keep, "nbits": nbits, "tasks": {}}
        print(f"[{name}]", flush=True)
        for task in TASKS:
            t0 = time.time()
            sc, bud, ns, per_sample = run_task(
                pipe, args.model, task, make_press, args.n, args.max_seq, saved_template,
                cache_factory=cache_factory)
            results[name]["tasks"][task] = {"score": sc, "budget": bud, "n": ns, "sample_scores": per_sample}
            checkpoint()
            print(f"    {task:22s} score={sc:.4f} (n={ns}, {time.time() - t0:.0f}s)", flush=True)

    print(f"\nSaved: {path}")


if __name__ == "__main__":
    main()
