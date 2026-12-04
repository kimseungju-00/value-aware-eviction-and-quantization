import argparse
import json
import sys

import numpy as np

__all__ = ["paired_bootstrap", "macro_paired_bootstrap", "pooled_paired_bootstrap",
           "load_row_scores", "main", "TASK_GROUPS"]

TASK_GROUPS = {
    "cont5": ["qasper", "hotpotqa", "gov_report", "multi_news", "musique"],
    "prec5": ["trec", "lcc", "repobench-p", "passage_count", "passage_retrieval_en"],
}


def _paired_diffs(a, b):
    if len(a) != len(b):
        raise ValueError(f"score lists differ in length: {len(a)} vs {len(b)}")
    diffs = [x - y for x, y in zip(a, b) if x is not None and y is not None]
    if not diffs:
        raise ValueError("no valid pairs: every sample errored for at least one method")
    return np.asarray(diffs, dtype=np.float64)


def _p_value(boot, n_boot):
    tail = min(float((boot <= 0).mean()), float((boot >= 0).mean()))
    return float(min(1.0, max(2.0 * tail, 1.0 / (n_boot + 1))))


def _summarize(diffs, boot, n_boot, alpha):
    lo, hi = np.quantile(boot, [alpha / 2, 1 - alpha / 2])
    return {
        "mean_diff": float(diffs.mean()),
        "ci_lo": float(lo),
        "ci_hi": float(hi),
        "p_value": _p_value(boot, n_boot),
        "n": int(diffs.size),
    }


def paired_bootstrap(a, b, n_boot=10000, seed=0, alpha=0.05):
    diffs = _paired_diffs(a, b)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, diffs.size, size=(n_boot, diffs.size))
    boot = diffs[idx].mean(axis=1)
    return _summarize(diffs, boot, n_boot, alpha)


def macro_paired_bootstrap(scores_a, scores_b, tasks=None, n_boot=10000, seed=0, alpha=0.05):
    tasks = sorted(scores_a) if tasks is None else list(tasks)
    if not tasks:
        raise ValueError("no tasks to compare")
    rng = np.random.default_rng(seed)
    per_task, task_diffs, task_boots = {}, [], []
    for t in tasks:
        diffs = _paired_diffs(scores_a[t], scores_b[t])
        idx = rng.integers(0, diffs.size, size=(n_boot, diffs.size))
        boot = diffs[idx].mean(axis=1)
        per_task[t] = _summarize(diffs, boot, n_boot, alpha)
        task_diffs.append(diffs.mean())
        task_boots.append(boot)
    macro_boot = np.mean(task_boots, axis=0)
    macro = _summarize(np.asarray(task_diffs), macro_boot, n_boot, alpha)
    macro["mean_diff"] = float(np.mean(task_diffs))
    macro["n"] = len(tasks)
    macro["per_task"] = per_task
    return macro


def pooled_paired_bootstrap(conds_a, conds_b, tasks=None, n_boot=10000, seed=0, alpha=0.05):
    if len(conds_a) != len(conds_b) or not conds_a:
        raise ValueError(
            f"need the same non-zero number of conditions on both sides, got {len(conds_a)} vs {len(conds_b)}")
    tasks = sorted(conds_a[0]) if tasks is None else list(tasks)
    if not tasks:
        raise ValueError("no tasks to compare")
    rng = np.random.default_rng(seed)
    per_task, task_diffs, task_boots = {}, [], []
    for t in tasks:
        pairs = [(ca[t], cb[t]) for ca, cb in zip(conds_a, conds_b)]
        length = len(pairs[0][0])
        if any(len(x) != length or len(y) != length for x, y in pairs):
            raise ValueError(f"task {t}: score lists differ in length across conditions")
        valid = [i for i in range(length) if all(x[i] is not None and y[i] is not None for x, y in pairs)]
        if not valid:
            raise ValueError(f"task {t}: no valid samples shared by every condition")
        diffs = np.mean([[x[i] - y[i] for i in valid] for x, y in pairs], axis=0)
        idx = rng.integers(0, diffs.size, size=(n_boot, diffs.size))
        boot = diffs[idx].mean(axis=1)
        per_task[t] = _summarize(diffs, boot, n_boot, alpha)
        task_diffs.append(diffs.mean())
        task_boots.append(boot)
    macro = _summarize(np.asarray(task_diffs), np.mean(task_boots, axis=0), n_boot, alpha)
    macro["mean_diff"] = float(np.mean(task_diffs))
    macro["n"] = len(tasks)
    macro["per_task"] = per_task
    return macro


def _row(acc, method, row):
    node = acc[method]
    return node if "tasks" in node and row == method else node[row]


def row_task_names(path, method, row):
    with open(path) as f:
        return list(_row(json.load(f)["accuracy"], method, row)["tasks"])


def _shared_tasks(specs):
    shared = set.intersection(*[set(row_task_names(*spec)) for spec in specs])
    if not shared:
        raise ValueError("no shared tasks between " + ", ".join(f"{p}[{m}/{r}]" for p, m, r in specs))
    return sorted(shared)


def load_row_scores(path, method, row, tasks=None):
    with open(path) as f:
        blob = _row(json.load(f)["accuracy"], method, row)["tasks"]
    wanted = list(blob) if tasks is None else list(tasks)
    absent = [t for t in wanted if t not in blob]
    if absent:
        raise ValueError(f"{path} [{method}/{row}] has no task(s) {absent}")
    missing = [t for t in wanted if "sample_scores" not in blob[t]]
    if missing:
        raise ValueError(
            f"{path} [{method}/{row}] has no sample_scores for {missing}: it predates per-sample "
            "score storage, so a paired comparison is impossible -- re-run it")
    return {t: blob[t]["sample_scores"] for t in wanted}


def _print_table(header, r, tasks):
    print(header)
    print(f"{'task':<24}{'n':>5}{'diff':>10}{'95% CI':>22}{'p':>9}")
    for t in tasks:
        s = r["per_task"][t]
        print(f"{t:<24}{s['n']:>5}{s['mean_diff']:>+10.4f}   [{s['ci_lo']:+.4f}, {s['ci_hi']:+.4f}]{s['p_value']:>9.4f}")
    print(f"{'MACRO (' + str(r['n']) + ' tasks)':<24}{'':>5}{r['mean_diff']:>+10.4f}   "
          f"[{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}]{r['p_value']:>9.4f}")


def pooled_main(argv):
    ap = argparse.ArgumentParser(
        prog="paired_bootstrap.py pooled",
        description="Pooled paired bootstrap of (A - B) over several conditions (model x rho). "
                    "Each spec is FILE:METHOD:ROW; --pool-a and --pool-b pair up positionally.")
    ap.add_argument("--pool-a", nargs="+", required=True)
    ap.add_argument("--pool-b", nargs="+", required=True)
    ap.add_argument("--tasks", nargs="+", default=None, help="restrict to these tasks (default: all shared)")
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    def parse(specs):
        return [tuple(spec.rsplit(":", 2)) for spec in specs]

    specs_a, specs_b = parse(args.pool_a), parse(args.pool_b)
    tasks = args.tasks if args.tasks else _shared_tasks(specs_a + specs_b)
    conds_a = [load_row_scores(*spec, tasks=tasks) for spec in specs_a]
    conds_b = [load_row_scores(*spec, tasks=tasks) for spec in specs_b]
    header = (f"A = {len(conds_a)} conditions ({args.pool_a[0].rsplit(':', 1)[-1]}, ...)   "
              f"B = {len(conds_b)} conditions   (positive = A better; samples resampled jointly)")
    _print_table(header, pooled_paired_bootstrap(conds_a, conds_b, tasks=tasks, n_boot=args.n_boot,
                                                 seed=args.seed), tasks)
    for name, group in TASK_GROUPS.items():
        if set(group) <= set(tasks):
            r = pooled_paired_bootstrap(conds_a, conds_b, tasks=group, n_boot=args.n_boot, seed=args.seed)
            print(f"{name:<24}{'':>5}{r['mean_diff']:>+10.4f}   [{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}]{r['p_value']:>9.4f}")
    return 0


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "pooled":
        return pooled_main(argv[1:])
    return _pair_main(argv)


def _pair_main(argv):
    ap = argparse.ArgumentParser(description="Paired bootstrap of (A - B) between two result rows.")
    ap.add_argument("file_a")
    ap.add_argument("method_a")
    ap.add_argument("row_a")
    ap.add_argument("file_b")
    ap.add_argument("method_b")
    ap.add_argument("row_b")
    ap.add_argument("--tasks", nargs="+", default=None, help="restrict to these tasks (default: all shared)")
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    spec_a = (args.file_a, args.method_a, args.row_a)
    spec_b = (args.file_b, args.method_b, args.row_b)
    tasks = args.tasks if args.tasks else _shared_tasks([spec_a, spec_b])
    sa = load_row_scores(*spec_a, tasks=tasks)
    sb = load_row_scores(*spec_b, tasks=tasks)
    r = macro_paired_bootstrap(sa, sb, tasks=tasks, n_boot=args.n_boot, seed=args.seed)

    _print_table(f"A = {args.method_a}/{args.row_a}   B = {args.method_b}/{args.row_b}   (positive = A better)",
                 r, tasks)
    return 0


if __name__ == "__main__":
    sys.exit(main())
