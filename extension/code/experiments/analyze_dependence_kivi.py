import json
import pathlib

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
RES = ROOT / "results"
MISTRAL, LLAMA = "Mistral-7B-Instruct-v0.3", "Llama-3.1-8B-Instruct"
MAIN = {
    ("CriticalKV", "4bit"): ("pyramidkv_headtohead_v1/value_aware_{m}.json", ["CriticalKV_hqq4bit"]),
    ("PyramidKV", "4bit"): ("pyramidkv_headtohead_v1/value_aware_{m}.json", ["PyramidKV_hqq4bit"]),
    ("CriticalKV", "2bit"): ("thesis_gapfill_v1/value_aware_{m}_e1.json", ["CriticalKV_hqq2bit"]),
    ("PyramidKV", "2bit"): ("thesis_gapfill_v1/value_aware_{m}_e1.json", ["PyramidKV_hqq2bit"]),
}


def scores(m, meth, point):
    rel, keys = MAIN[(meth, point)]
    node = json.loads((RES / rel.format(m=m)).read_text())["accuracy"]
    for k in keys:
        node = node[k]
    if "tasks" not in node:
        node = next(iter(node.values()))
    return {t: v["sample_scores"] for t, v in node["tasks"].items()}
T = "passage_retrieval_en"
RHO = {"4bit": "0.4", "2bit": "0.8"}
SEL = {"CriticalKV": "crit", "PyramidKV": "pyr"}
NB, rng = 10000, np.random.default_rng(0)


def axis_scores(m, row):
    p = RES / "kivi_axis_v1" / f"value_aware_{m}_{row}.json"
    return json.loads(p.read_text())["accuracy"][row]["tasks"][T]["sample_scores"] if p.exists() else None


def gap(s, c):
    s, c = np.asarray(s, float), np.asarray(c, bool)
    r, w = s[c], s[~c]
    if len(r) <= 2 or len(w) <= 2:
        return {"D": None, "n_right": int(len(r)), "n_wrong": int(len(w))}
    b = r[rng.integers(0, len(r), (NB, len(r)))].mean(1) - w[rng.integers(0, len(w), (NB, len(w)))].mean(1)
    lo, hi = np.quantile(b, [0.025, 0.975])
    return {"D": float(r.mean() - w.mean()), "ci": [float(lo), float(hi)], "acc": float(c.mean()),
            "n_right": int(len(r)), "n_wrong": int(len(w))}


out = {}
for point, b in (("4bit", 4), ("2bit", 2)):
    for meth, key in SEL.items():
        variants = {"main_tok": lambda m: scores(m, meth, point)[T],
                    "ch": lambda m: axis_scores(m, f"{meth}_hqq{b}_ch")}
        if meth == "CriticalKV":
            variants["deferred_tok"] = lambda m: axis_scores(m, f"{meth}_hqq{b}_tok")
        for var, get in variants.items():
            s_all, c_all = [], []
            for m in (MISTRAL, LLAMA):
                sc = get(m)
                res = [x for x in json.loads((RES / f"gold_span_selectors_v3/span_{m}.json").read_text())["results"] if x]
                for x in res:
                    if sc[x["idx"]] is not None:
                        s_all.append(x["survival"][RHO[point]]["body"][key]); c_all.append(sc[x["idx"]] > 0.5)
            r = gap(s_all, c_all)
            out[f"{meth}|{point}|{var}"] = r
            d = "   n/a" if r["D"] is None else f"{r['D']:+.3f} [{r['ci'][0]:+.3f},{r['ci'][1]:+.3f}] acc {r['acc']:.2f}"
            print(f"{meth:10s} {point} {var:12s} D {d}  (right {r['n_right']}, wrong {r['n_wrong']})")

(RES / "dependence_kivi_v1").mkdir(exist_ok=True)
(RES / "dependence_kivi_v1" / "summary.json").write_text(json.dumps(out, indent=1))
