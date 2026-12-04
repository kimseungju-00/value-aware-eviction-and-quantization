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
sys.path.insert(0, _HERE)

import transformers

transformers.logging.set_verbosity_error()
import logging

logging.getLogger("kvpress").setLevel(logging.ERROR)
from transformers import pipeline

from common.qwen_fix import assert_answers_are_clean
from common.sampled_decoding import SamplingConfig, patch_pipe_sampling
from run_perf_value_aware import run_task

TASKS = ["qasper", "hotpotqa", "gov_report", "multi_news", "musique",
         "trec", "lcc", "repobench-p", "passage_count", "passage_retrieval_en"]
ROWS = {
    "greedy_check": (SamplingConfig(temperature=0.0), ["hotpotqa", "qasper"]),
    "sample_nothink": (SamplingConfig(temperature=0.7, top_p=0.8, top_k=20), TASKS),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--rows", default="greedy_check,sample_nothink")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--max_seq", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(_EXT_CODE, "..", "results", "qwen3_sampling_diag_v1",
                                                  "qwen3_sampling_diag.json"))
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    if os.path.exists(args.out):
        raise FileExistsError(args.out)

    pipe = pipeline("kv-press-text-generation", model=args.model, device="cuda",
                    dtype=torch.bfloat16, model_kwargs={"attn_implementation": "flash_attention_2"})
    tok = pipe.tokenizer
    saved_template = tok.chat_template
    if tok.bos_token is None:
        tok.bos_token = ""
    assert_answers_are_clean(pipe, args.model)

    results = {"model": args.model, "n": args.n, "seed": args.seed, "accuracy": {}}
    for name in args.rows.split(","):
        cfg, tasks = ROWS[name]
        patch_pipe_sampling(pipe, cfg, seed=args.seed)
        results["accuracy"][name] = {"config": cfg.__dict__, "tasks": {}}
        print(f"[{name}] {cfg}", flush=True)
        for task in tasks:
            t0 = time.time()
            sc, _, ns, per = run_task(pipe, args.model, task, None, args.n, args.max_seq, saved_template)
            results["accuracy"][name]["tasks"][task] = {"score": sc, "n": ns, "sample_scores": per}
            with open(args.out + ".tmp", "w") as f:
                json.dump(results, f, indent=2)
            os.replace(args.out + ".tmp", args.out)
            print(f"    {task:22s} score={sc:.4f} (n={ns}, {time.time() - t0:.0f}s)", flush=True)
    print("Saved", args.out)


if __name__ == "__main__":
    main()
