"""Run the agent on one dataset under one config (baseline | task | content | both).

    python3 run_eval.py --dataset tickets --config both --limit 2

Each task gets a fresh folder with only agent-visible files, is graded by the 
dataset's verify.py, and is logged to results/<dataset>/<config>.jsonl.
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
import content 
import policy  

ROOT = os.path.dirname(os.path.abspath(__file__))
DATASETS = os.path.join(ROOT, "assignment2", "datasets")
SPARTACUS_HOME = os.environ.get(
    "SPARTACUS_HOME", os.path.join(os.path.dirname(ROOT), "Spartacus"))
sys.path.insert(0, SPARTACUS_HOME)

from spartacus import Harness, provider  
from spartacus.tools import Tool  


MODEL = "gemini-3.5-flash-lite"
MAX_TURNS = 40
CONFIGS = {"baseline": (False, False), "task": (True, False),
           "content": (False, True), "both": (True, True)}
WRAPPED_TOOLS = ("read_file", "grep", "bash")
PROMPT = ("Read INSTRUCTIONS.md and follow it to answer the request in task.json. "
          "Write your final answer to answer.json in the format INSTRUCTIONS.md specifies.")


# metrics: count every model call, including any made by context compaction
class Meter:
    def __init__(self):
        self.reset()

    def reset(self):
        self.requests = self.input_tokens = self.output_tokens = self.tool_calls = 0
        self.wait = 0.0  

    def on_event(self, kind, payload):
        if kind == "tool_start":
            self.tool_calls += 1


class QuotaExhausted(BaseException):
    """Quota or API outage: raised past run_task's `except Exception` so the sweep stops
    and the task is not recorded as a FAIL."""


METER = Meter()
RPM = float(os.environ.get("RPM", "14")) 
QUOTA_RETRIES = 5
_complete = provider.complete
_last_call = [0.0]


def _counted_complete(*args, **kwargs):
    for attempt in range(QUOTA_RETRIES + 1):
        gap = 60.0 / RPM - (time.monotonic() - _last_call[0])
        if gap > 0:
            time.sleep(gap)
            METER.wait += gap
        _last_call[0] = time.monotonic()
        try:
            reply = _complete(*args, **kwargs)
            break
        except RuntimeError as error:
            if not any("HTTP %s" % code in str(error) for code in ("429", "500", "502", "503", "504")):
                raise
            if attempt == QUOTA_RETRIES or "PerDay" in str(error):
                raise QuotaExhausted(str(error)[:300])
            time.sleep(65) 
            METER.wait += 65
    METER.requests += 1
    METER.input_tokens += reply["usage"].get("input", 0)
    METER.output_tokens += reply["usage"].get("output", 0)
    return reply


provider.complete = _counted_complete  

# task setup and grading
def load_tasks(env):
    incoming = os.path.join(env, "incoming")
    tasks = []
    for name in sorted(os.listdir(incoming)):
        if name.endswith(".json"):
            with open(os.path.join(incoming, name), encoding="utf-8") as handle:
                tasks.append(json.load(handle))
    return sorted(tasks, key=lambda task: task.get("seq", 0))


def build_workdir(env, task, workdir):
    """Copy only the agent-visible files for one task into a fresh directory."""
    if os.path.exists(workdir):
        shutil.rmtree(workdir)
    os.makedirs(workdir)
    for name in os.listdir(env):
        if name in ("incoming", "scenarios"):
            continue
        src = os.path.join(env, name)
        if os.path.isfile(src):
            shutil.copy(src, workdir)
    scenario = task.get("scenario")
    if scenario:
        wanted = re.sub(r"[^a-z0-9]", "", scenario.lower())
        folder = next(name for name in os.listdir(os.path.join(env, "scenarios"))
                      if re.sub(r"[^a-z0-9]", "", name.lower()) == wanted)
        shutil.copytree(os.path.join(env, "scenarios", folder), workdir, dirs_exist_ok=True)
    with open(os.path.join(workdir, "task.json"), "w", encoding="utf-8") as handle:
        json.dump(task, handle, indent=2)


def read_answer(workdir):
    try:
        with open(os.path.join(workdir, "answer.json"), encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, ValueError):
        return None


def verify(dataset, tid, workdir):
    """Run the dataset's own verify.py; True on PASS."""
    result = subprocess.run(
        [sys.executable, os.path.join(DATASETS, dataset, "verify.py"),
         "--tid", tid, "--answer", os.path.join(workdir, "answer.json")],
        capture_output=True, text=True)
    return result.returncode == 0

# content reuse
def wrap_tools(harness, reuse, timer):
    wrapped = []
    for name in WRAPPED_TOOLS:
        base = harness.tools.get(name)
        if base is None:
            continue

        def run(_base=base, _name=name, **args):
            output = _base.run(**args)
            start = time.perf_counter()
            output = reuse.process(_name, args, str(output))
            timer["content"] += time.perf_counter() - start
            return output

        wrapped.append(Tool(base.name, base.spec, run))
    for item in wrapped:
        harness.tools[item.name] = item

# main loop
def run_task(dataset, env, task, workdir, task_reuse, content_on):
    build_workdir(env, task, workdir)
    METER.reset()
    timer = {"lookup": 0.0, "content": 0.0}
    record = {"tid": task["tid"], "seq": task.get("seq"), "reused": False,
              "reused_from": None}
    start = time.perf_counter()

    match = None
    if task_reuse is not None:
        t0 = time.perf_counter()
        match = task_reuse.lookup(task)
        timer["lookup"] = time.perf_counter() - t0

    if match is not None:
        record["reused"], record["reused_from"] = True, match.get("source")
        record["similarity"] = match.get("similarity")
        with open(os.path.join(workdir, "answer.json"), "w", encoding="utf-8") as handle:
            json.dump(match["answer"], handle, indent=2)
    else:
        harness = Harness(workdir, model=MODEL, on_event=METER.on_event,
                          max_turns=MAX_TURNS, enable_subagents=False, persist=False)
        reuse = content.ContentReuse() if content_on else None
        if reuse:
            wrap_tools(harness, reuse, timer)
        try:
            harness.run(PROMPT)
        except Exception as error:  
            record["error"] = "%s: %s" % (type(error).__name__, error)
        if reuse:
            record["content"] = dict(reuse.stats) 
        with open(os.path.join(workdir, "transcript.json"), "w", encoding="utf-8") as handle:
            json.dump(harness.messages, handle, indent=1, default=str)

    record["seconds"] = round(time.perf_counter() - start - METER.wait, 3)
    record["throttle_seconds"] = round(METER.wait, 1)
    answer = read_answer(workdir)
    record["passed"] = verify(dataset, task["tid"], workdir)
    if task_reuse is not None and not record["reused"] and record["passed"] and answer:
        task_reuse.add(task, answer)  # index only verified answers
    record.update({"requests": METER.requests, "tool_calls": METER.tool_calls,
                   "input_tokens": METER.input_tokens, "output_tokens": METER.output_tokens,
                   "lookup_seconds": round(timer["lookup"], 4),
                   "content_seconds": round(timer["content"], 4)})
    return record


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--config", choices=CONFIGS, default="baseline")
    parser.add_argument("--limit", type=int, help="run only the first N tasks")
    parser.add_argument("--tid", help="run only this task id")
    parser.add_argument("--resume", action="store_true",
                        help="keep tasks already in the results file and run only the rest")
    args = parser.parse_args(argv)

    env = os.path.join(DATASETS, args.dataset, "env")
    tasks = load_tasks(env)
    if args.tid:
        tasks = [task for task in tasks if task["tid"] == args.tid]
    if args.limit:
        tasks = tasks[:args.limit]

    use_task, use_content = CONFIGS[args.config]
    task_reuse = policy.TaskReuse(args.dataset, env) if use_task else None

    out_dir = os.path.join(ROOT, "results", args.dataset)
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "%s.jsonl" % args.config)
    run_root = os.path.join(ROOT, "runs", args.dataset, args.config)

    done = {}
    if args.resume and os.path.exists(out_path):
        with open(out_path, encoding="utf-8") as handle:
            done = {r["tid"]: r for r in map(json.loads, handle) if r.get("tid")}
        for task in tasks:  # rebuild the index as if the earlier tasks had just run
            r = done.get(task["tid"])
            if task_reuse is None or r is None or not r["passed"] or r["reused"]:
                continue
            answer = read_answer(os.path.join(run_root, task["tid"]))
            if answer:
                task_reuse.add(task, answer)

    passed = sum(done[t["tid"]]["passed"] for t in tasks if t["tid"] in done)
    with open(out_path, "a" if done else "w", encoding="utf-8") as out:
        for i, task in enumerate(tasks, 1):
            if task["tid"] in done:
                continue
            record = run_task(args.dataset, env, task, os.path.join(run_root, task["tid"]),
                              task_reuse, use_content)
            out.write(json.dumps(record) + "\n")
            out.flush()
            passed += record["passed"]
            print("[%s/%s %d/%d] %s %s%s  req=%d tools=%d in_tok=%d %.1fs" % (
                args.dataset, args.config, i, len(tasks), record["tid"],
                "PASS" if record["passed"] else "FAIL",
                " (reused)" if record["reused"] else "",
                record["requests"], record["tool_calls"], record["input_tokens"],
                record["seconds"]), flush=True)
    print("accuracy %d/%d -> %s" % (passed, len(tasks), out_path))


if __name__ == "__main__":
    main()
