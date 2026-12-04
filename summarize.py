"""Build the four-config comparison table and plots from results/<dataset>/<config>.jsonl.

    python3 summarize.py
"""

import argparse
import csv
import json
import os

ROOT = os.path.dirname(os.path.abspath(__file__))
CONFIGS = ["baseline", "task", "content", "both"]
COLORS = dict(zip(CONFIGS, ["#257de0", "#f47230", "#00b894", "#f2a600"]))  
METRICS = [("input_tokens", "input tokens"), ("tool_calls", "tool calls"),
           ("requests", "model requests"), ("seconds", "completion time (s)")]


def load(results):
    runs = {}
    for dataset in sorted(os.listdir(results)):
        folder = os.path.join(results, dataset)
        if not os.path.isdir(folder) or dataset == "offline":
            continue
        for config in CONFIGS:
            path = os.path.join(folder, config + ".jsonl")
            if os.path.exists(path):
                with open(path, encoding="utf-8") as handle:
                    records = [json.loads(line) for line in handle if line.strip()]
                if records:
                    runs.setdefault(dataset, {})[config] = {r["tid"]: r for r in records}
    return runs


def summarise(runs):
    rows = []
    for dataset, configs in runs.items():
        present = [c for c in CONFIGS if c in configs]
        common = set.intersection(*(set(configs[c]) for c in present))
        if not common:
            continue
        for config in present:
            recs = [configs[config][tid] for tid in sorted(common)]
            n = len(recs)
            row = {"dataset": dataset, "config": config, "tasks": n,
                   "accuracy": round(100 * sum(r["passed"] for r in recs) / n, 1),
                   "reused": sum(r.get("reused", False) for r in recs)}
            for key, _ in METRICS:
                row[key] = round(sum(r[key] for r in recs) / n, 2)
            row["overhead_ms"] = round(1000 * sum(r.get("lookup_seconds", 0) + r.get("content_seconds", 0)
                                                  for r in recs) / n, 2)
            row["errors"] = sum("error" in r for r in recs)
            rows.append(row)
    for row in rows:  
        base = next((b for b in rows if b["dataset"] == row["dataset"] and b["config"] == "baseline"), None)
        for key, _ in METRICS:
            row[key + "_vs_base_pct"] = (round(100 * (row[key] / base[key] - 1), 1)
                                        if base and base[key] else "")
    return rows


def overall(rows):
    """Task-weighted means across datasets, one row per config."""
    out = []
    for config in CONFIGS:
        sel = [r for r in rows if r["config"] == config]
        n = sum(r["tasks"] for r in sel)
        if not n:
            continue
        row = {"dataset": "ALL", "config": config, "tasks": n,
               "accuracy": round(sum(r["accuracy"] * r["tasks"] for r in sel) / n, 1),
               "reused": sum(r["reused"] for r in sel), "errors": sum(r["errors"] for r in sel),
               "overhead_ms": round(sum(r["overhead_ms"] * r["tasks"] for r in sel) / n, 2)}
        for key, _ in METRICS:
            row[key] = round(sum(r[key] * r["tasks"] for r in sel) / n, 2)
        out.append(row)
    base = next((r for r in out if r["config"] == "baseline"), None)
    for row in out:
        for key, _ in METRICS:
            row[key + "_vs_base_pct"] = round(100 * (row[key] / base[key] - 1), 1) if base and base[key] else ""
    return out


def write(rows, totals, results):
    fields = list(rows[0])
    with open(os.path.join(results, "summary.csv"), "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows + totals)
    lines = ["# Live runs: four configurations", "",
             "Means per task over the tasks every config ran. Percentages are versus that dataset's baseline.", "",
             "| dataset | config | tasks | accuracy % | reused | input tokens | tool calls | requests | time s | overhead ms | errors |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]

    def pct(row, key):
        change = row[key + "_vs_base_pct"]
        return "" if change == "" or row["config"] == "baseline" else " (%+.0f%%)" % change

    for row in totals + rows:
        lines.append("| %s | %s | %d | %.1f | %d | %.0f%s | %.1f%s | %.1f%s | %.1f%s | %.1f | %d |" % (
            row["dataset"], row["config"], row["tasks"], row["accuracy"], row["reused"],
            row["input_tokens"], pct(row, "input_tokens"), row["tool_calls"], pct(row, "tool_calls"),
            row["requests"], pct(row, "requests"), row["seconds"], pct(row, "seconds"),
            row["overhead_ms"], row["errors"]))
    with open(os.path.join(results, "summary.md"), "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")


def plot(rows, totals, results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#999999",
                         "xtick.color": "#666666", "ytick.color": "#666666"})

    def tidy(ax):
        ax.grid(axis="y", color="#e5e5e5", lw=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)

    # Efficiency vs correctness, overall
    configs = [r["config"] for r in totals]
    fig, axes = plt.subplots(1, len(METRICS), figsize=(13, 3.4))
    for ax, (key, label) in zip(axes, METRICS):
        bars = ax.bar(configs, [r[key] for r in totals], color=[COLORS[c] for c in configs],
                      width=0.65, edgecolor="white", linewidth=2)
        for bar, r in zip(bars, totals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                    "%.0f%% acc" % r["accuracy"], ha="center", va="bottom", fontsize=7, color="#191919")
        ax.set_title("mean " + label + " per task", color="#191919")
        tidy(ax)
    fig.suptitle("Efficiency vs correctness, all datasets (bar label = verified accuracy)", color="#191919")
    fig.tight_layout()
    fig.savefig(os.path.join(results, "live_overall.png"), dpi=160)
    plt.close(fig)

    # Performance across datasets
    datasets = sorted({r["dataset"] for r in rows})
    width = 0.8 / len(CONFIGS)
    fig, ax = plt.subplots(figsize=(11, 3.6))
    for i, config in enumerate(CONFIGS):
        xs, ys = [], []
        for j, ds in enumerate(datasets):
            r = next((x for x in rows if x["dataset"] == ds and x["config"] == config), None)
            if r:
                xs.append(j + (i - 1.5) * width)
                ys.append(r["input_tokens"])
        ax.bar(xs, ys, width=width, color=COLORS[config], label=config, edgecolor="white", linewidth=1.5)
    ax.set_xticks(range(len(datasets)), datasets)
    ax.set_ylabel("mean input tokens per task")
    ax.legend(frameon=False, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    ax.set_title("Input tokens by dataset and configuration", color="#191919", pad=24)
    tidy(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(results, "live_by_dataset.png"), dpi=160)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Summarise live four-config runs.")
    parser.add_argument("--results", default=os.path.join(ROOT, "results"))
    args = parser.parse_args(argv)
    rows = summarise(load(args.results))
    if not rows:
        print("no live results under %s yet" % args.results)
        return 1
    totals = overall(rows)
    write(rows, totals, args.results)
    plot(rows, totals, args.results)
    with open(os.path.join(args.results, "summary.md"), encoding="utf-8") as handle:
        print(handle.read())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
