import argparse
import gc
import json
import os
import sys
import time

import numpy as np
import torch

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

_HERE = os.path.dirname(os.path.abspath(__file__))
_EXT_CODE = os.path.dirname(_HERE)
sys.path.insert(0, _EXT_CODE)

import transformers

transformers.logging.set_verbosity_error()
import logging

logging.getLogger("kvpress").setLevel(logging.ERROR)

from transformers import pipeline
from kvpress import CriticalKVPress, SnapKVPress

from common.qwen_fix import (
    assert_answers_are_clean,
    strip_thinking,
    thinking_kwargs,
    thinking_token_budget,
)
from src.eval.evaluator import DATASET2PROMPT, TASK_MAX_NEW, score_sample
from src.eval.longbench_loader import load_task

RAW_TASKS = {"lcc", "repobench-p"}
BUDGETS = [0.05, 0.10, 0.15, 0.20, 0.30, 0.50]
QUANT_ISOMEM_RHOS = [0.10, 0.20, 0.40]


def _snap(k, window):
    return SnapKVPress(compression_ratio=round(1 - k, 4), window_size=window)


def paired_suite_specs(window):
    return [
        ("FullKV", None, [1.0]),
        ("SnapKV", lambda k: _snap(k, window), BUDGETS),
        ("CriticalKV", lambda k: CriticalKVPress(_snap(k, window), first_stage_ratio=0.5), BUDGETS),
    ]


def quant_isomem_ext_specs(window):
    return [
        ("CriticalKV", lambda k: CriticalKVPress(_snap(k, window), first_stage_ratio=0.5), QUANT_ISOMEM_RHOS),
    ]


def select_rows(specs, names):
    if names is None:
        return specs
    known = {n for n, _, _ in specs}
    unknown = [n for n in names if n not in known]
    if unknown:
        raise ValueError(f"unknown row name(s) {unknown}; available: {sorted(known)}")
    return [s for s in specs if s[0] in set(names)]


def row_key(name, keep):
    return name if keep in (1.0, None) else f"{name}_{round(keep * 100)}"


def guard_output_path(path, partial_mode, overwrite):
    if partial_mode and not overwrite and os.path.exists(path):
        raise FileExistsError(
            f"{path} already exists and this is a partial-row run that would replace it; "
            "use a fresh --outdir, or pass --overwrite if that is really intended")


def _split(s, task):
    pre, post = DATASET2PROMPT[task].split("{context}", 1)
    return pre + s["context"], post.replace("{input}", s.get("input", ""))


def _truncate(tok, ctx, q, max_seq):
    b = max_seq - len(tok(q, add_special_tokens=False)["input_ids"]) - 64
    ci = tok(ctx, add_special_tokens=False)["input_ids"]
    if len(ci) > b:
        h = b // 2
        ctx = tok.decode(ci[:h] + ci[-h:], skip_special_tokens=True)
    return ctx, q


def patch_pipe_for_quantized_cache(pipe):
    pipe._remove_answer_from_cache = lambda cache, cache_seq_lengths: None


def run_task(pipe, model, task, make_press, n, max_seq, saved_template, max_error_rate=0.2,
            cache_factory=None):
    tok = pipe.tokenizer
    tok.chat_template = None if task in RAW_TASKS else saved_template
    mn = thinking_token_budget(model, TASK_MAX_NEW.get(task, 32), task=task)
    tkw = thinking_kwargs(model)

    press = make_press() if make_press is not None else None
    if press is not None:
        press._budget_log = []
    sample_scores = []
    for s in load_task(task, max_samples=n):
        ctx, q = _truncate(tok, *_split(s, task), max_seq)
        try:
            kw = {"press": press} if press is not None else {}
            if cache_factory is not None:
                kw["cache"] = cache_factory()
            ans = pipe(ctx, question=q, max_new_tokens=mn, **kw, **tkw)["answer"]
        except Exception as e:
            print(f"      sample error: {type(e).__name__} {str(e)[:60]}")
            sample_scores.append(None)
            torch.cuda.empty_cache()
            continue
        ans = strip_thinking(ans)
        if task not in RAW_TASKS:
            ans = ans.strip()
        gold = s.get("answers", [])
        gold = [gold] if isinstance(gold, str) else gold
        sample_scores.append(score_sample(ans, gold, task, s.get("all_classes")))

    scores = [x for x in sample_scores if x is not None]
    n_err = len(sample_scores) - len(scores)
    if sample_scores and n_err / len(sample_scores) > max_error_rate:
        raise RuntimeError(
            f"{task}: error rate {n_err}/{len(sample_scores)} exceeds {max_error_rate:.0%}; "
            "refusing to report a mean over the surviving samples")
    budget = float(np.mean(press._budget_log)) if getattr(press, "_budget_log", None) else None
    torch.cuda.empty_cache()
    return (float(np.mean(scores)) if scores else 0.0), budget, len(scores), sample_scores


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mistralai/Mistral-7B-Instruct-v0.3")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--tasks", nargs="+", default=["qasper", "hotpotqa", "gov_report", "multi_news", "musique",
                                                     "trec", "lcc", "repobench-p", "passage_count", "passage_retrieval_en"])
    ap.add_argument("--max_seq", type=int, default=10000)
    ap.add_argument("--window", type=int, default=32)
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--paired-suite", action="store_true",
                       help="FullKV, and SnapKV and CriticalKV at keep ratios 5-50%% (bf16)")
    group.add_argument("--quant-isomem", action="store_true",
                       help="CriticalKV (bf16) at keep ratios 10, 20 and 40%%")
    ap.add_argument("--rows", nargs="+", default=None)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--outdir", default=os.path.join(_EXT_CODE, "..", "results"))
    args = ap.parse_args()
    mname = args.model.split("/")[-1]

    specs = paired_suite_specs(args.window) if args.paired_suite else quant_isomem_ext_specs(args.window)
    specs = select_rows(specs, args.rows)

    outdir = os.path.abspath(args.outdir)
    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, f"value_aware_{mname}.json")
    guard_output_path(path, partial_mode=True, overwrite=args.overwrite)

    def checkpoint(results):
        payload = {"model": mname, "window": args.window, "n": args.n, "accuracy": results}
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(payload, f, indent=2)
        os.replace(tmp, path)

    print(f"Loading {args.model}  [GPU={os.environ.get('CUDA_VISIBLE_DEVICES', '?')}]")
    pipe = pipeline("kv-press-text-generation", model=args.model, device="cuda",
                    torch_dtype=torch.bfloat16,
                    model_kwargs={"attn_implementation": "flash_attention_2"})
    tok = pipe.tokenizer
    saved_template = tok.chat_template
    if tok.bos_token is None:
        tok.bos_token = ""
    assert_answers_are_clean(pipe, args.model)
    print("Loaded\n")

    results = {}
    print(f"=== {mname} | accuracy (n={args.n}, tasks={args.tasks}) ===\n")
    for name, factory, budgets in specs:
        results[name] = {}
        for keep in budgets:
            rk = row_key(name, keep)
            results[name][rk] = {"keep": keep, "tasks": {}}
            print(f"[{rk}]")
            for task in args.tasks:
                mk = None if factory is None else (lambda k=keep, f=factory: f(k))
                t0 = time.time()
                sc, bud, ns, per_sample = run_task(
                    pipe, args.model, task, mk, args.n, args.max_seq, saved_template)
                results[name][rk]["tasks"][task] = {
                    "score": sc, "budget": bud, "n": ns, "sample_scores": per_sample}
                checkpoint(results)
                print(f"    {task:12s} score={sc:.4f} budget={bud or 0:.4f} "
                      f"(n={ns}, {time.time() - t0:.0f}s)")
            gc.collect()
            torch.cuda.empty_cache()
            checkpoint(results)
    print(f"\nSaved: {path}")


if __name__ == "__main__":
    main()
