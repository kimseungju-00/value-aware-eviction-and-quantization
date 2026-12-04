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

from transformers import pipeline
from kvpress import CriticalKVPress, SnapKVPress, PyramidKVPress
from kvpress.presses.base_press import BasePress

from common.qwen_fix import assert_answers_are_clean
from common.selection_overlap import topk_mask, overlap_stats, random_jaccard
from src.eval.longbench_loader import load_task
from run_perf_value_aware import _split, _truncate, RAW_TASKS, thinking_kwargs

TASKS = ["qasper", "hotpotqa", "gov_report", "multi_news", "musique",
         "trec", "lcc", "repobench-p", "passage_count", "passage_retrieval_en"]
RHOS = [0.10, 0.20, 0.40, 0.80]
WINDOW = 32
PAIRS = [("crit", "pyr"), ("crit", "snap"), ("snap", "pyr")]


class OverlapRecorderPress(BasePress):

    def __init__(self):
        self.layers = []

    def compress(self, module, hidden_states, keys, values, attentions, kwargs):
        k_len = keys.shape[2]
        snap_scores = SnapKVPress(window_size=WINDOW).score(
            module, hidden_states, keys, values, attentions, kwargs)
        layer = {}
        for rho in RHOS:
            cr = round(1 - rho, 4)
            n_kept = int(k_len * (1 - cr))
            crit_scores = CriticalKVPress(SnapKVPress(compression_ratio=cr, window_size=WINDOW),
                                          first_stage_ratio=0.5).score(
                module, hidden_states, keys, values, attentions, kwargs)
            n_pyr = PyramidKVPress(compression_ratio=cr, window_size=WINDOW, beta=20).get_layer_budget(
                module, k_len)
            masks = {"crit": topk_mask(crit_scores, n_kept),
                     "snap": topk_mask(snap_scores, n_kept),
                     "pyr": topk_mask(snap_scores, n_pyr)}
            entry = {f"{a}_{b}": overlap_stats(masks[a], masks[b]) for a, b in PAIRS}
            entry["random_jaccard_crit_pyr"] = random_jaccard(n_kept, n_pyr, k_len)
            entry["random_jaccard_equal"] = random_jaccard(n_kept, n_kept, k_len)
            entry["n_kept"], entry["n_pyr"] = n_kept, n_pyr
            layer[str(rho)] = entry
        self.layers.append(layer)
        return keys, values


def layer_mean(layers):
    out = {}
    for rho in layers[0]:
        out[rho] = {}
        for key, val in layers[0][rho].items():
            if isinstance(val, dict):
                out[rho][key] = {m: sum(L[rho][key][m] for L in layers) / len(layers) for m in val}
            else:
                out[rho][key] = sum(L[rho][key] for L in layers) / len(layers)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mistralai/Mistral-7B-Instruct-v0.3")
    ap.add_argument("--n", type=int, default=20, help="samples per task")
    ap.add_argument("--max_seq", type=int, default=10000)
    ap.add_argument("--outdir", default=os.path.join(_EXT_CODE, "..", "results", "selection_overlap_v1"))
    args = ap.parse_args()
    mname = args.model.split("/")[-1]
    os.makedirs(args.outdir, exist_ok=True)
    path = os.path.join(args.outdir, f"overlap_{mname}.json")
    if os.path.exists(path):
        raise FileExistsError(path)

    print(f"Loading {args.model}  [GPU={os.environ.get('CUDA_VISIBLE_DEVICES', '?')}]", flush=True)
    pipe = pipeline("kv-press-text-generation", model=args.model, device="cuda",
                    dtype=torch.bfloat16, model_kwargs={"attn_implementation": "flash_attention_2"})
    tok = pipe.tokenizer
    saved_template = tok.chat_template
    if tok.bos_token is None:
        tok.bos_token = ""
    assert_answers_are_clean(pipe, args.model)
    tkw = thinking_kwargs(args.model)

    results = {}
    for task in TASKS:
        tok.chat_template = None if task in RAW_TASKS else saved_template
        t0 = time.time()
        per_sample = []
        for s in load_task(task, max_samples=args.n):
            ctx, q = _truncate(tok, *_split(s, task), args.max_seq)
            press = OverlapRecorderPress()
            with torch.no_grad():
                pipe(ctx, question=q, max_new_tokens=1, press=press, **tkw)
            per_sample.append({"n_layers": len(press.layers), **layer_mean(press.layers)})
            torch.cuda.empty_cache()
        results[task] = per_sample
        with open(path + ".tmp", "w") as f:
            json.dump({"model": mname, "rhos": RHOS, "n": args.n, "tasks": results}, f, indent=1)
        os.replace(path + ".tmp", path)
        r80 = sum(x["0.8"]["crit_pyr"]["jaccard"] for x in per_sample) / len(per_sample)
        r10 = sum(x["0.1"]["crit_pyr"]["jaccard"] for x in per_sample) / len(per_sample)
        print(f"  {task:22s} J(crit,pyr) rho10={r10:.3f} rho80={r80:.3f}  ({time.time() - t0:.0f}s)", flush=True)
    print(f"\nSaved: {path}")


if __name__ == "__main__":
    main()
