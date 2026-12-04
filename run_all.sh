#!/bin/sh
# All experiments: 4 configs x 8 datasets, first LIMIT tasks each. Re-run to resume.
set -e
cd "$(dirname "$0")"
LIMIT="${LIMIT:-15}"
mkdir -p logs
for d in tickets bugs docs citations hosts configs code revisions; do
  for c in baseline task content both; do
    if [ -f "results/$d/$c.jsonl" ] && [ "$(wc -l < "results/$d/$c.jsonl")" -ge "$LIMIT" ]; then
      continue
    fi
    python3 -u run_eval.py --dataset "$d" --config "$c" --limit "$LIMIT" --resume >> "logs/${d}_${c}.log" 2>&1
    tail -n 1 "logs/${d}_${c}.log"
  done
done
