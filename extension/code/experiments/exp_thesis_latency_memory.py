import argparse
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

from transformers import pipeline, DynamicCache, QuantizedCache
from kvpress import CriticalKVPress, SnapKVPress, PyramidKVPress

from src.eval.evaluator import DATASET2PROMPT
from src.eval.longbench_loader import load_task
from common.kv_bytes import kv_cache_bytes

LENGTHS = [4000, 8000, 12000]
GEN = 64
REPEAT = 3
WINDOW = 32


def critical(k):
    return CriticalKVPress(SnapKVPress(compression_ratio=round(1 - k, 4), window_size=WINDOW),
                           first_stage_ratio=0.5)


def pyramid(k):
    return PyramidKVPress(compression_ratio=round(1 - k, 4), window_size=WINDOW, beta=20)


CONDITIONS = [
    ("FullKV", None, 1.0, None, None),
    ("CriticalKV_bf16", critical, 0.10, None, None),
    ("PyramidKV_bf16", pyramid, 0.10, None, None),
    ("CriticalKV_hqq8", critical, 0.20, 8, None),
    ("CriticalKV_hqq8+compile", critical, 0.20, 8, "decode"),
    ("CriticalKV_hqq8+compile_full_static", critical, 0.20, 8, "full_static"),
    ("CriticalKV_hqq4", critical, 0.40, 4, None),
    ("CriticalKV_hqq4+compile", critical, 0.40, 4, "decode"),
    ("CriticalKV_hqq4+compile_full_static", critical, 0.40, 4, "full_static"),
    ("PyramidKV_hqq4", pyramid, 0.40, 4, None),
    ("PyramidKV_hqq4+compile", pyramid, 0.40, 4, "decode"),
    ("CriticalKV_hqq2", critical, 0.80, 2, None),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mistralai/Mistral-7B-Instruct-v0.3")
    ap.add_argument("--lengths", default=",".join(map(str, LENGTHS)))
    ap.add_argument("--repeat", type=int, default=REPEAT)
    ap.add_argument("--outdir", default=os.path.join(_EXT_CODE, "..", "results", "thesis_latency_memory_v1"))
    args = ap.parse_args()
    lengths = [int(x) for x in args.lengths.split(",")]
    mname = args.model.split("/")[-1]
    os.makedirs(args.outdir, exist_ok=True)
    path = os.path.join(args.outdir, f"latency_{mname}.json")
    if os.path.exists(path):
        raise FileExistsError(f"{path} already exists; use a fresh --outdir or remove it first")

    print(f"Loading {args.model}  [GPU={os.environ.get('CUDA_VISIBLE_DEVICES', '?')}]", flush=True)
    pipe = pipeline("kv-press-text-generation", model=args.model, device="cuda",
                    dtype=torch.bfloat16, model_kwargs={"attn_implementation": "flash_attention_2"})
    tok = pipe.tokenizer
    hf = pipe.model
    torch.cuda.synchronize()
    weights_gb = torch.cuda.memory_allocated() / 1e9
    print(f"Loaded (weights resident: {weights_gb:.2f} GB)\n", flush=True)

    raw = load_task("hotpotqa", max_samples=12)
    big = " ".join(s["context"] for s in raw)
    pre, _ = DATASET2PROMPT["hotpotqa"].split("{context}", 1)
    full_ids = tok(pre + big, add_special_tokens=False, return_tensors="pt").input_ids
    if full_ids.shape[1] < max(lengths):
        raise ValueError(f"prompt only {full_ids.shape[1]} tokens < {max(lengths)}")

    dyn_hf = torch.compile(hf, dynamic=True)
    static_hf = torch.compile(hf, dynamic=False)
    fns = {None: (hf, hf), "decode": (hf, dyn_hf), "full_static": (static_hf, static_hf)}

    def cache_factory(nbits):
        if nbits is None:
            return DynamicCache()
        return QuantizedCache(backend="hqq", config=hf.config, nbits=nbits,
                              axis_key=1, axis_value=1, q_group_size=64, residual_length=32)

    def run(fn_pair, press_factory, keep, nbits, ids, record_tokens=False):
        prefill_fn, decode_fn = fn_pair
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        press = press_factory(keep) if press_factory is not None else None
        n = ids.shape[1]
        cache = cache_factory(nbits)
        with torch.no_grad(), (press(hf) if press is not None else _null()):
            t0 = time.time()
            pos = torch.arange(n, device=ids.device).unsqueeze(0)
            out = prefill_fn(ids, past_key_values=cache, position_ids=pos, use_cache=True, logits_to_keep=1)
            torch.cuda.synchronize()
            ttft = time.time() - t0
        kv_prefill = kv_cache_bytes(cache)
        with torch.no_grad():
            cur = out.logits[:, -1:].argmax(-1)
            tokens = [cur.item()] if record_tokens else None
            t1 = time.time()
            for i in range(GEN - 1):
                pos = torch.tensor([[n + i]], device=ids.device)
                cur = decode_fn(cur, past_key_values=cache, position_ids=pos,
                               use_cache=True).logits[:, -1:].argmax(-1)
                if record_tokens:
                    tokens.append(cur.item())
            torch.cuda.synchronize()
            tpot = (time.time() - t1) / max(GEN - 1, 1)
            kv_end = kv_cache_bytes(cache)
            cached_len = cache.get_seq_length()
        peak_gb = torch.cuda.max_memory_allocated() / 1e9
        return {"ttft_s": ttft, "tpot_ms": tpot * 1000, "peak_gb": peak_gb,
                "kv_bytes_prefill": kv_prefill, "kv_bytes_end": kv_end,
                "cached_len_end": cached_len}, tokens

    results = {"model": mname, "gen": GEN, "repeat": args.repeat, "weights_gb": weights_gb,
               "gpu": torch.cuda.get_device_name(0), "lengths": {}}

    def checkpoint():
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(results, f, indent=2)
        os.replace(tmp, path)

    for length in lengths:
        ids = full_ids[:, :length].to(hf.device)
        lr = {}
        toks = {}
        print(f"[length={length}]", flush=True)
        for name, pf, keep, nbits, compiled in CONDITIONS:
            fn = fns[compiled]
            try:
                run(fn, pf, keep, nbits, ids)
                ms = [run(fn, pf, keep, nbits, ids)[0] for _ in range(args.repeat)]
                _, toks[name] = run(fn, pf, keep, nbits, ids, record_tokens=True)
            except Exception as e:
                print(f"  {name}: FAILED -- {type(e).__name__}: {str(e)[:200]}", flush=True)
                lr[name] = {"error": f"{type(e).__name__}: {str(e)[:200]}"}
                continue
            row = {k: float(np.mean([m[k] for m in ms])) for k in ("ttft_s", "tpot_ms", "peak_gb")}
            row.update({k + "_std": float(np.std([m[k] for m in ms])) for k in ("ttft_s", "tpot_ms")})
            row.update({k: ms[0][k] for k in ("kv_bytes_prefill", "kv_bytes_end", "cached_len_end")})
            row.update({"keep": keep, "nbits": nbits or 16, "compile_mode": compiled})
            lr[name] = row
            print(f"  {name:<24} TTFT={row['ttft_s']:.3f}s  TPOT={row['tpot_ms']:.2f}ms  "
                  f"peak={row['peak_gb']:.2f}GB  KV={row['kv_bytes_prefill'] / 2**20:.1f}MiB", flush=True)
        for base, var in (("CriticalKV_hqq8", "+compile"), ("CriticalKV_hqq8", "+compile_full_static"), ("CriticalKV_hqq4", "+compile"),
                          ("CriticalKV_hqq4", "+compile_full_static"), ("PyramidKV_hqq4", "+compile")):
            a, b = toks.get(base), toks.get(base + var)
            if a and b:
                lr[base + var]["token_agreement_vs_eager"] = sum(x == y for x, y in zip(a, b)) / len(a)
        results["lengths"][str(length)] = lr
        checkpoint()

    print(f"\nSaved: {path}")


class _null:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


if __name__ == "__main__":
    main()
