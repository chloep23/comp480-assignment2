"""Offline evaluation (no model calls): grades every task-reuse decision with
verify.py and measures content-reuse savings. Writes results/offline/.

    python3 offline_eval.py          # --all adds threads and logs
"""

import argparse
import csv
import importlib.util
import os
import re
import sys
import time
import content
import minhash
import policy
from run_eval import DATASETS, ROOT, load_tasks 
from spartacus.tools import core_tools

REPORT = ["tickets", "bugs", "docs", "citations", "hosts", "configs", "code", "revisions"]
ALL = REPORT + ["threads", "logs"]
CORPUS = {"hosts", "configs", "code", "revisions", "threads", "logs"}
THRESHOLDS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
CONTENT_SIMS = [0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
OUT = os.path.join(ROOT, "results", "offline")
COLORS = {"blue": "#257de0", "orange": "#f47230"} 


def load_grader(dataset):
    """The dataset's own verify.py `grade` function, imported instead of run as a process."""
    path = os.path.join(DATASETS, dataset, "verify.py")
    spec = importlib.util.spec_from_file_location("verify_" + dataset, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return lambda tid, answer: all(ok for ok, _ in module.grade(tid, answer).values())


# task-level reuse
def task_reuse_run(dataset, threshold, validate, grade):
    env = os.path.join(DATASETS, dataset, "env")
    pol = policy.TaskReuse(dataset, env, threshold=threshold, validate=validate)
    tasks = load_tasks(env)
    reused = wrong = 0
    start = time.perf_counter()
    for task in tasks:
        match = pol.lookup(task)
        if match:
            reused += 1
            wrong += not grade(task["tid"], match["answer"])
    ms = (time.perf_counter() - start) * 1000 / len(tasks)
    return {"dataset": dataset, "threshold": threshold, "validate": validate,
            "tasks": len(tasks), "reused": reused, "correct": reused - wrong, "wrong": wrong,
            "lookup_ms": round(ms, 2)}


def task_reuse(datasets):
    rows = []
    for ds in datasets:
        grade = load_grader(ds)
        default = policy.rules_for(ds, os.path.join(DATASETS, ds, "env")).threshold
        for t in sorted(set(THRESHOLDS + [default])):
            for validate in (True, False):
                row = task_reuse_run(ds, t, validate, grade)
                row["default"] = t == default
                rows.append(row)
        best = next(r for r in rows if r["dataset"] == ds and r["default"] and r["validate"])
        print("task    %-10s threshold %.2f: reused %2d/%d, wrong %d, %.1f ms/lookup"
              % (ds, best["threshold"], best["reused"], best["tasks"], best["wrong"], best["lookup_ms"]))
    return rows

# content-level reuse
def rebuild(fold, base):
    """Invert ContentReuse._diff: base lines + a [reuse] note -> the full lines."""
    lines, out, p, i = fold.split("\n"), [], 0, 1
    while i < len(lines):
        head = lines[i]
        i += 1
        new = []
        while i < len(lines) and not lines[i].startswith("[reuse]"):
            new.append(lines[i].split("\t", 1)[1])
            i += 1
        span = re.search(r" lines? (\d+)(?:-(\d+))?(: not present here| replaced by:)$", head)
        if span:
            a, b = int(span.group(1)) - 1, int(span.group(2) or span.group(1))
            out += base[p:a] + new
            p = b
        else:
            k = int(re.search(r"inserted after .* line (\d+):$", head).group(1))
            out += base[p:k] + new
            p = k
    return out + base[p:]


def content_run(dataset, min_sim, check):
    root = os.path.join(DATASETS, dataset, "env", "scenarios")
    content.MIN_SIMILARITY = min_sim
    chars_in = chars_out = folded = outputs = bad = 0
    seconds = 0.0
    for scenario in sorted(os.listdir(root)):
        folder = os.path.join(root, scenario)
        read = {t.name: t for t in core_tools(folder)}["read_file"]
        files = sorted(os.path.relpath(os.path.join(b, f), folder)
                       for b, _, names in os.walk(folder) for f in names)
        reuse, shown = content.ContentReuse(), {}
        for path in files:
            raw = read.run(path=path)
            start = time.perf_counter()
            out = reuse.process("read_file", {"path": path}, raw)
            seconds += time.perf_counter() - start
            outputs += 1
            chars_in += len(raw)
            chars_out += len(out)
            if out != raw:
                folded += 1
                base = re.search(r"earlier result of `read_file (.*?)`", out).group(1)
                if check and "identical to" not in out:
                    bad += rebuild(out, content._lines(shown[base])) != content._lines(raw)
            shown[path] = raw
    return {"dataset": dataset, "min_similarity": min_sim, "outputs": outputs, "folded": folded,
            "chars_in": chars_in, "chars_out": chars_out,
            "tokens_saved": (chars_in - chars_out) // 4,
            "saved_pct": round(100 * (1 - chars_out / chars_in), 1),
            "overhead_ms": round(seconds * 1000 / outputs, 2),
            "rebuild_errors": bad if check else ""}


def content_reuse(datasets):
    default = content.MIN_SIMILARITY
    rows = []
    for ds in [d for d in datasets if d in CORPUS]:
        for s in sorted(set(CONTENT_SIMS + [default])):
            row = content_run(ds, s, check=(s == default))
            row["default"] = s == default
            rows.append(row)
        best = next(r for r in rows if r["dataset"] == ds and r["default"])
        print("content %-10s %5.1f%% saved, %d/%d folded, %d rebuild errors, %.1f ms/output"
              % (ds, best["saved_pct"], best["folded"], best["outputs"],
                 best["rebuild_errors"], best["overhead_ms"]))
    content.MIN_SIMILARITY = default
    return rows

# minhash estimator accuracy
def minhash_accuracy():
    import itertools
    import json
    with open(os.path.join(DATASETS, "tickets", "env", "history.jsonl"), encoding="utf-8") as f:
        texts = [(r["subject"] + "\n" + r["body"]) for r in map(json.loads, f)]
    sets = [minhash.shingles(t) for t in texts]
    sigs = [minhash.signature_of_set(s) for s in sets]
    errs = [abs(minhash.jaccard(sets[i], sets[j]) - minhash.similarity(sigs[i], sigs[j]))
            for i, j in itertools.combinations(range(len(texts)), 2)]
    return {"pairs": len(errs), "mean_abs_error": round(sum(errs) / len(errs), 4),
            "max_abs_error": round(max(errs), 3)}

# output
def write_csv(rows, name):
    with open(os.path.join(OUT, name), "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_summary(task_rows, content_rows, accuracy):
    lines = ["# Offline evaluation", "",
             "MinHash estimator on tickets history: %(pairs)d pairs, mean |error| %(mean_abs_error)s, "
             "max %(max_abs_error)s." % accuracy, "",
             "## Task-level reuse (history-only index, chosen thresholds)", "",
             "| dataset | threshold | reused | wrong (with field check) | wrong (similarity only) | lookup ms |",
             "|---|---|---|---|---|---|"]
    for r in task_rows:
        if r["default"] and r["validate"]:
            twin = next(x for x in task_rows if x["dataset"] == r["dataset"]
                        and x["threshold"] == r["threshold"] and not x["validate"])
            lines.append("| %s | %.2f | %d/%d | %d | %d (of %d) | %.1f |" % (
                r["dataset"], r["threshold"], r["reused"], r["tasks"], r["wrong"],
                twin["wrong"], twin["reused"], r["lookup_ms"]))
    if content_rows:
        lines += ["", "## Content-level reuse (every scenario, each file read once)", "",
                  "| dataset | outputs folded | chars saved | ~tokens saved | rebuild errors | overhead ms/output |",
                  "|---|---|---|---|---|---|"]
        for r in content_rows:
            if r["default"]:
                lines.append("| %s | %d/%d | %.1f%% | %d | %s | %.1f |" % (
                    r["dataset"], r["folded"], r["outputs"], r["saved_pct"],
                    r["tokens_saved"], r["rebuild_errors"], r["overhead_ms"]))
    with open(os.path.join(OUT, "summary.md"), "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")


def plot(task_rows, content_rows, datasets):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#999999", "axes.labelcolor": "#191919",
                         "xtick.color": "#666666", "ytick.color": "#666666"})

    # Impact of the similarity threshold: one panel per dataset.
    cols = 4
    rows_n = (len(datasets) + cols - 1) // cols
    fig, axes = plt.subplots(rows_n, cols, figsize=(12, 3 * rows_n), sharex=True, squeeze=False)
    for ax, ds in zip(axes.flat, datasets):
        for validate, style in ((True, "-"), (False, "--")):
            pts = sorted((r["threshold"], r["correct"], r["wrong"]) for r in task_rows
                         if r["dataset"] == ds and r["validate"] == validate)
            xs = [p[0] for p in pts]
            ax.plot(xs, [p[1] for p in pts], style, color=COLORS["blue"], lw=2, marker="o", ms=4)
            ax.plot(xs, [p[2] for p in pts], style, color=COLORS["orange"], lw=2, marker="o", ms=4)
        chosen = next(r["threshold"] for r in task_rows if r["dataset"] == ds and r["default"])
        ax.axvline(chosen, color="#999999", lw=1, ls=":")
        ax.set_title(ds, color="#191919")
        ax.grid(axis="y", color="#e5e5e5", lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
    for ax in axes.flat[len(datasets):]:
        ax.set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel("MinHash similarity threshold")
    for ax in axes[:, 0]:
        ax.set_ylabel("incoming tasks")
    handles = [plt.Line2D([], [], color=COLORS["blue"], lw=2, label="correct reuses"),
               plt.Line2D([], [], color=COLORS["orange"], lw=2, label="wrong reuses"),
               plt.Line2D([], [], color="#666666", lw=2, label="with field check"),
               plt.Line2D([], [], color="#666666", lw=2, ls="--", label="similarity only"),
               plt.Line2D([], [], color="#999999", lw=1, ls=":", label="chosen threshold")]
    fig.legend(handles=handles, loc="upper center", ncol=5, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(os.path.join(OUT, "task_threshold.png"), dpi=160)
    plt.close(fig)

    if not content_rows:
        return
    # Content-level savings per corpus dataset at the chosen similarity.
    best = [r for r in content_rows if r["default"]]
    fig, ax = plt.subplots(figsize=(7, 3.2))
    names = [r["dataset"] for r in best]
    vals = [r["saved_pct"] for r in best]
    bars = ax.bar(names, vals, color=COLORS["blue"], width=0.6, edgecolor="white", linewidth=2)
    for bar, r in zip(bars, best):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                "%.0f%%\n%.1f ms/output" % (r["saved_pct"], r["overhead_ms"]),
                ha="center", va="bottom", fontsize=8, color="#191919")
    ax.set_ylabel("tool-output characters saved (%)")
    ax.set_ylim(0, max(vals + [10]) * 1.35)
    ax.grid(axis="y", color="#e5e5e5", lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("Content-level reuse: savings and overhead per read", color="#191919")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "content_savings.png"), dpi=160)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Offline MinHash evaluation (no model calls).")
    parser.add_argument("--all", action="store_true", help="include threads and logs")
    args = parser.parse_args(argv)
    datasets = ALL if args.all else REPORT
    os.makedirs(OUT, exist_ok=True)

    accuracy = minhash_accuracy()
    print("minhash estimator: %(pairs)d pairs, mean |error| %(mean_abs_error)s" % accuracy)
    task_rows = task_reuse(datasets)
    content_rows = content_reuse(ALL) 
    write_csv(task_rows, "task_reuse.csv")
    write_csv(content_rows, "content_reuse.csv")
    write_summary(task_rows, content_rows, accuracy)
    plot(task_rows, content_rows, datasets)
    print("wrote %s" % OUT)


if __name__ == "__main__":
    sys.exit(main())
