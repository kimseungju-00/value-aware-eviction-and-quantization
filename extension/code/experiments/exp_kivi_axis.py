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

from exp_thesis_gapfill import TASKS, N, WINDOW, critical, pyramid

ROWS = {}
for _sel, _f in (("CriticalKV", critical), ("PyramidKV", pyramid)):
    for _b, _k in ((4, 0.40), (2, 0.80)):
        ROWS[f"{_sel}_hqq{_b}_tok"] = (_f, _k, _b, "token")
        ROWS[f"{_sel}_hqq{_b}_ch"] = (_f, _k, _b, "channel")


def main():
    import transformers
    transformers.logging.set_verbosity_error()
    import logging
    logging.getLogger("kvpress").setLevel(logging.ERROR)
    from transformers import pipeline
    import kvpress
    from common.kivi_axis_cache import KiviAxisHQQCache
    from common.qwen_fix import assert_answers_are_clean
    from run_perf_value_aware import run_task, patch_pipe_for_quantized_cache

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mistralai/Mistral-7B-Instruct-v0.3")
    ap.add_argument("--rows", required=True, help="comma-separated subset of " + ",".join(ROWS))
    ap.add_argument("--tag", default=None)
    ap.add_argument("--n", type=int, default=N)
    ap.add_argument("--max_seq", type=int, default=10000)
    ap.add_argument("--outdir", default=os.path.join(_EXT_CODE, "..", "results", "kivi_axis_v1"))
    args = ap.parse_args()
    rows = args.rows.split(",")
    unknown = [r for r in rows if r not in ROWS]
    if unknown:
        raise ValueError(f"unknown rows {unknown}; choose from {list(ROWS)}")
    mname = args.model.split("/")[-1]
    tag = args.tag or "_".join(rows)
    os.makedirs(args.outdir, exist_ok=True)
    path = os.path.join(args.outdir, f"value_aware_{mname}_{tag}.json")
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

    results = {}

    def checkpoint():
        payload = {"model": mname, "window": WINDOW, "n": args.n, "defer": True, "accuracy": results}
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(payload, f, indent=2)
        os.replace(tmp, path)

    for name in rows:
        factory, keep, nbits, key_mode = ROWS[name]

        def cache_factory(nb=nbits, km=key_mode):
            return KiviAxisHQQCache(pipe.model.config, nbits=nb, key_mode=km, defer=True,
                                    q_group_size=64, residual_length=32)

        results[name] = {"keep": keep, "nbits": nbits, "key_mode": key_mode, "defer": True, "tasks": {}}
        print(f"[{name}]", flush=True)
        for task in TASKS:
            t0 = time.time()
            sc, bud, ns, per_sample = run_task(pipe, args.model, task, lambda f=factory, k=keep: f(k),
                                               args.n, args.max_seq, saved_template, cache_factory=cache_factory)
            results[name]["tasks"][task] = {"score": sc, "budget": bud, "n": ns, "sample_scores": per_sample}
            checkpoint()
            print(f"    {task:22s} score={sc:.4f} (n={ns}, {time.time() - t0:.0f}s)", flush=True)
    print(f"\nSaved: {path}")


if __name__ == "__main__":
    main()
