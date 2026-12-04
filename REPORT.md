# Assignment 2 Report

# Implementation

The three required files are `minhash.py`, `policy.py` and `content.py`. Spartacus doesn't come with an evaluation loop, so I also wrote `run_eval.py` (runs one dataset under one configuration), `run_all.sh` (runs the whole sweep), `offline_eval.py` (everything I could measure without calling the model) and `summarize.py` (makes the four-configuration table and plots). I didn't change any of the harness or dataset files.

## MinHash and LSH (`minhash.py`)

I lowercase the text and split it into words with the regex `[a-z0-9]+(?:[-_.:/][a-z0-9]+)*`, so identifiers like `E-1042` and `v4.2.7` stay as one word. The shingles are three-word shingles.

For the signature I used 128 hash functions of the form we saw in class, `h_i(x) = (a_i·x + b_i) mod p`, with `p = 2^61 − 1` and `a_i`, `b_i` drawn from `random.Random(480)` so they're the same every run. `x` is a 64-bit BLAKE2b hash of the shingle (Python's `hash()` is salted per process, so signatures would change between runs). The similarity is the fraction of signature components that match, which estimates Jaccard.

For LSH, I cut the signature into `b` bands of `r = 128/b` rows, and two items become candidates if any band matches. The chance of becoming a candidate is `1 − (1 − J^r)^b`, an S-curve with its midpoint around `(1/b)^(1/r)`. Candidates are then re-scored with the full signature.

On all 9,730 pairs of `tickets` history records, my estimate was off from the exact Jaccard by 0.0136 on average (max 0.103), within the expected spread of `sqrt(J(1−J)/128) ≈ 0.044`. LSH recall on the same pairs:

| bands × rows | midpoint | J in [0.2, 0.4) | J in [0.4, 0.6) | J ≥ 0.6 |
|---|---|---|---|---|
| 32 × 4 | ≈ 0.42 | 12/78 | 5/9 | 9/9 |
| **64 × 2** | ≈ 0.13 | **76/78** | **9/9** | **9/9** |

Paraphrased duplicates go as low as about 0.2 Jaccard, so I used 64 × 2 for task reuse (history only has 60–140 records, so extra candidates are cheap). For content reuse I used 32 × 4, because there I only want close near-duplicates.

## Task-level reuse (`policy.py`)

MinHash only tells us how similar two tasks are, so I had to decide when that's enough. My policy has two stages, and both have to pass:

1. Retrieve with MinHash: I query the task against every history record plus every earlier task whose answer already passed `verify.py`. A candidate needs a similarity of at least the dataset's threshold.
2. Validate with exact fields: the candidate's normalized answer-deciding fields (taken from each dataset's `INSTRUCTIONS.md`) have to equal the task's.

| dataset | fields that must match | text hashed | threshold |
|---|---|---|---|
| tickets | product, error code (`E-1042` = `e1042`), platform | subject + body | **0.60** |
| bugs | exception (no module prefix), top frame (no line numbers), version `major.minor` | title + body + stack trace | **0.30** |
| docs | identifier (`CHG/INC/POL-nnnn`, `REL-n.n`) and status class (approved = authorised, etc.) | title + body | 0.15 |
| citations | DOI, title tokens, (surname, initial) authors in order, venue via `db.json` abbreviations, year | raw citation | 0.15 |
| corpus datasets | scenario (`FLT1646` = `FLT-1646`), kind, target | subject + body | 0.15 |

If multiple valid candidates disagree, I don't reuse anything and just run the agent. New answers only get added to the index after `verify.py` passes.

For `docs`, `citations` and the corpus datasets, the fields fully decide the answer, so I set the threshold low (0.15) so paraphrased duplicates (around 0.2–0.35) still get reused. For `tickets` and `bugs`, the "cue" that decides the answer is only in the text, so the threshold actually matters. In `tickets`, cue-flipped hard negatives go up to 0.53 and edited duplicates start at 0.65, so I picked 0.60 in between (this gives up paraphrased duplicates, since no threshold separates them from cue flips). In `bugs`, same-key unrelated bugs go up to 0.24 and duplicates start around 0.29, so I picked 0.30. I got these ranges from each dataset's `MANIFEST.json` and README. The policy itself only reads `env/history.jsonl` and `env/db.json`.

## Content-level reuse (`content.py`)

The runner replaces Spartacus's `read_file`, `grep` and `bash` tools (using `extra_tools`) and sends every output through `ContentReuse`, with one instance per task. If an output is exactly the same as an earlier one, it becomes a one-line reference. I only fold near-duplicates for `read_file`, since two searches can look alike but answer different questions. For a `read_file` output over 600 characters:

1. Find a base with MinHash (32 × 4) among earlier outputs the model has already seen in full. Before hashing I replace every number with `0`, so two snapshots that only differ in numbers still match. The base needs a similarity of at least 0.6.
2. Diff the real text line by line with `difflib` and send a `[reuse]` note instead of the full output:

```
[reuse] read_file config/test.yaml: 49 lines, the same as the earlier result of `read_file config/canary.yaml` (50 lines) except for the changes below. Every other line equals `read_file config/canary.yaml` exactly.
[reuse] read_file config/canary.yaml line 12 replaced by:
12	  host: db-test-02.internal   # per environment
[reuse] read_file config/canary.yaml line 17: not present here
```

3. Fall back to the original output if the note would be more than 60% of the original size.

This doesn't lose anything important because MinHash only picks which earlier output to compare against. The diff itself is exact, so every changed line is shown word for word and every line that isn't shown is identical to one the model already has.

## Runner (`run_eval.py`)

For each task in `seq` order, the runner makes a fresh folder with only the files the agent is allowed to see, tries task reuse first, otherwise runs the agent, grades the answer with `verify.py`, and indexes the answer if it passed. It records pass/fail, model requests and input/output tokens (by wrapping `provider.complete`), tool calls and completion time including the MinHash overhead. Since I was on the free tier, it throttles itself to 14 requests per minute, and I subtract that waiting from the time.

# Results

## Offline evaluation (no model calls)

`offline_eval.py` runs every incoming task and scenario through my code and grades each decision with the dataset's verifier, in about 75 seconds.

### Task-level reuse

The index only has history here (no new answers get indexed), so this is a lower bound on what happens live. I also ran it with similarity only (`validate=False`) to compare.

| dataset | threshold | tasks reused | wrong (my policy) | wrong (similarity only) | lookup time |
|---|---|---|---|---|---|
| tickets | 0.60 | 12/70 (17%) | **0** | 3 of 12 | 1.1 ms |
| bugs | 0.30 | 13/60 (22%) | **0** | 8 of 18 | 1.6 ms |
| docs | 0.15 | 19/60 (32%) | **0** | 2 of 2 | 1.7 ms |
| citations | 0.15 | 21/70 (30%) | **0** | 15 of 29 | 0.4 ms |
| hosts | 0.15 | 12/40 (30%) | **0** | 2 of 2 | 0.7 ms |
| configs | 0.15 | 12/40 (30%) | **0** | 3 of 4 | 0.7 ms |
| code | 0.15 | 12/40 (30%) | **0** | 2 of 2 | 0.7 ms |
| revisions | 0.15 | 9/40 (22%) | **0** | 7 of 8 | 0.8 ms |
| **total** | | **110/420 (26%)** | **0** | **42 of 77** | |

My policy skips the agent on 110 of 420 tasks with no wrong answers, while similarity alone would have reused 77 and gotten 42 of them wrong.

### Impact of the threshold

![Correct and wrong reuses vs threshold](results/offline/task_threshold.png)

`task_threshold.png` shows correct (blue) and wrong (orange) reuses as the threshold changes, with my field check (solid) and with similarity only (dashed). With the field check, wrong reuses stay at zero for every dataset except `tickets` (and `bugs` at 0.1). For `tickets`, 0.6 is the lowest threshold with no wrong reuses.

### Content-level reuse

For every scenario of the six corpus datasets, I simulated reading each file once with Spartacus's `read_file` tool and passed the outputs through `ContentReuse` (estimating tokens as characters / 4).

| dataset | outputs folded | characters saved | ≈ tokens saved | rebuilt exactly | overhead per output |
|---|---|---|---|---|---|
| hosts | 151/175 | **42.1%** | 46,346 | 151/151 | 4.6 ms |
| configs | 164/212 | **45.8%** | 52,689 | 164/164 | 4.2 ms |
| code | 139/283 | **59.7%** | 113,356 | 139/139 | 4.6 ms |
| revisions | 152/198 | **48.5%** | 52,602 | 152/152 | 6.0 ms |
| threads | 0/710 | 0.0% | 0 | — | 3.8 ms |
| logs | 0/181 | 0.0% | 0 | — | 8.3 ms |

All 606 folded outputs rebuild exactly into the original. Since tool results stay in the message history and get re-sent every turn, the real input-token savings should add up over a task. The content threshold mattered a lot less than the task threshold: savings were the same from 0.4 to 0.8 and only dropped at 0.9 (configs to 10.6%, code to 38.2%).

![Content-level savings and overhead](results/offline/content_savings.png)

## Live agent runs (four configurations)

I evaluated 8 datasets: 4 record-based (`tickets`, `bugs`, `docs`, `citations`) and 4 corpus-based (`hosts`, `configs`, `code`, `revisions`), all with `gemini-3.5-flash-lite` and the same prompt. I ran the first 3 tasks of each dataset, so 24 tasks × 4 configurations = 96 runs.

Overall (mean per task, change vs. baseline):

| config | accuracy | tasks reused | input tokens | tool calls | model requests | time (s) | MinHash overhead |
|---|---|---|---|---|---|---|---|
| baseline | 20/24 (83.3%) | 0 | 107,036 | 11.5 | 12.5 | 70.7 | 0 ms |
| task only | **23/24 (95.8%)** | 6 | 91,566 (−14%) | 8.4 (**−27%**) | 9.1 (**−27%**) | 36.0 (−49%) | 1.0 ms |
| content only | 20/24 (83.3%) | 0 | 98,797 (−8%) | 11.5 (0%) | 12.5 (0%) | 38.7 (−45%) | 119 ms |
| both | 21/24 (87.5%) | 6 | 135,440 (+26%) | 9.2 (−20%) | 9.9 (−21%) | 49.6 (−30%) | 85 ms |

Per dataset (input tokens per task, accuracy out of 3, ♻ = one task answered by task reuse):

| dataset | baseline | task only | content only | both |
|---|---|---|---|---|
| tickets | 64,591 (1/3) | 32,094 (3/3) | 37,290 (3/3) | 67,656 (3/3) |
| bugs | 146,086 (3/3) | 328,934 (3/3) | 88,381 (2/3) | 108,269 (2/3) |
| docs | 80,286 (3/3) | 34,301 (3/3) ♻ | 69,055 (3/3) | 19,747 (3/3) ♻ |
| citations | 154,222 (2/3) | 151,228 (2/3) ♻ | 295,890 (2/3) | 684,172 (2/3) ♻ |
| hosts | 78,649 (3/3) | 22,158 (3/3) ♻ | 82,272 (3/3) | 54,165 (3/3) ♻ |
| configs | 71,459 (3/3) | 8,396 (3/3) ♻♻ | 42,827 (3/3) | 59,313 (3/3) ♻♻ |
| code | 147,317 (3/3) | 112,232 (3/3) | 60,197 (3/3) | 49,415 (3/3) |
| revisions | 113,678 (2/3) | 43,187 (3/3) ♻ | 114,461 (1/3) | 40,779 (2/3) ♻ |

![Efficiency vs correctness](results/live_overall.png)

![Input tokens by dataset](results/live_by_dataset.png)

Task reuse hit 6 times live (`docs`, `citations`, `hosts`, `revisions` and twice in `configs`) and all 6 were correct, each costing 0 requests and about 1 ms instead of 10–22 requests in the baseline. None of the content-reuse failures came from lost information: `bugs` `T-8d0531` and `citations` `T-aeee29` had 0 folds, in `revisions` `T-73df3b` the one fold was correct but the agent mixed up two revisions, and `revisions` `T-5e8199` also failed in the baseline. Since the model isn't deterministic, some per-dataset differences are run-to-run variation (for example `bugs` "task only" used more tokens than baseline with no reuse at all).

## Overhead vs. savings

A task-reuse lookup takes about 1 ms and saves a whole agent run when it hits (10–22 requests live). Content reuse costs 4–8 ms per output offline and about 120 ms per task live, and saves 42–60% of tool output on the corpus datasets. Both overheads are thousands of times smaller than one model request.

# Answers to the questions

**1. When is task reuse beneficial?**

When the stream has repeats and the answer depends on fields you can check. Offline it skipped the agent on 17–32% of tasks. It works best on `docs` and `citations`, where the answer only depends on the request, and on the corpus datasets, where `scenario`, `kind` and `target` fully describe the request and the agent would otherwise read a whole directory. It helps less in `tickets`, where the deciding cue is buried in free text, so a high threshold is needed and paraphrased duplicates are lost.

A duplicate eliminates agent execution entirely when it passes both the similarity threshold and the field check, and all matching candidates agree on the answer. Then the verified answer is written straight to `answer.json` and the agent never starts. In the live runs this happened on 6 of 24 tasks, which each cost 0 requests, 0 tool calls and about 1 ms instead of 10–22 requests in the baseline.

**2. Is high similarity sufficient for safe reuse?**

No. `tickets` task `T-bcf21d` is 0.78 similar to history record `H-f5ea55`, since both are the same SyncVault `E-1359` complaint, but one is on macOS and the other on Android, and the resolution guide has a platform exception. Similarity alone would have reused the wrong resolution (`R-03`). My method avoids this because a candidate also has to match the task's normalized answer-deciding fields (here product, error code and platform), so the platform mismatch rejects it. The opposite case also happens: `T-c24ed9` matches `H-fc4cec` on every field but has a different cue sentence and a different answer, and the 0.6 threshold rejects it (similarity 0.51). Overall, similarity alone made 42 wrong reuses and my policy made 0.

**3. How does the similarity threshold affect performance?**

A lower threshold finds more duplicates (especially paraphrases around 0.2–0.35) but lets in more hard negatives, many of which are 0.7–0.93 similar since only one word changed. `tickets` shows the trade-off: at 0.1 there are 16 correct reuses but 13 wrong ones, and at 0.6 there are 12 correct and 0 wrong. Raising it past 0.6 only loses correct reuses (6 at 0.9).

One threshold doesn't fit every dataset. With the field check, `docs`, `citations` and the corpus datasets have no wrong reuses even at 0.1, while `tickets` needs 0.6 to get to zero. Using 0.6 everywhere would cut `docs` from 19 reuses to 14 and `configs` from 12 to 7 for no safety gain, so the threshold should depend on how much of the answer the fields explain.

**4. When is content-level reuse effective?**

When the files a task reads are near-copies with a few important differences. `code` saved the most (59.7% of tool-output characters) because the payment adapters share one template, so after the first one the rest shrink to a few changed lines. When testing, one `code` task's tool output was cut from 31,401 to 15,421 characters. `hosts`, `configs` and `revisions` saved 42–49%.

It helps less on `logs` and `threads` (0%). In `logs`, every line has its own timestamp and host name, so two logs are only about 0.27 similar and no line repeats exactly. In `threads`, the repetition is quoted text inside different emails, which whole-file matching can't find. It also depends on the agent: live on `hosts` it used `grep` instead of reading files, so nothing got folded.

**5. Which optimization is more valuable?**

Compared to baseline (20/24), task reuse got 23/24 with −14% input tokens, −27% tool calls and −49% time, while content reuse got 20/24 with −8% input tokens, 0% tool calls and −45% time (−22% and −19% tokens without the runaway `T-3f588b` run). Task reuse is more valuable when it applies, since a hit removes the whole run, so it cuts tool calls and requests, not just tokens. All 6 of its reuses were correct, but only because the policy is conservative, since a wrong reuse can't be recovered. Content reuse doesn't change tool calls, because the agent still makes the same calls and just gets shorter outputs, and none of its failures came from a fold. The time differences are mostly noise from Gemini's server retries. I would prefer task reuse for streams with many repeated requests and checkable fields (like support tickets), and content reuse for tasks that read many similar files (like config audits). Using both gave the biggest reduction once the runaway run is left out (−46% input tokens, −20% tool calls).

**6. What are the limitations of MinHash for agents?**

MinHash measures word overlap, not meaning. Paraphrases of the same task only share 20–35% of their shingles, while changing one important token (`approved` → `rejected`, a platform, a year) barely lowers the similarity but changes the answer. For content reuse, whole-file MinHash misses repeated pieces inside different files and doesn't help when every line differs slightly.

The overhead outweighs the savings when nothing repeats: on `threads` it spends 3.8 ms per output for 0% savings, and on a stream with no duplicates every task lookup is wasted. It's also not worth it for short outputs, which is why I skip anything under 600 characters. At this scale these costs are milliseconds, but they grow with the history size and output length.

One improvement would be to only hash the answer-deciding parts, like the cue sentences in `tickets`, so true duplicates and cue flips separate more cleanly.

# Reproducing the results

All randomness is fixed: the MinHash hash functions use `random.Random(480)`, and the datasets are the provided seeded builds.

```bash
# 1. Put the Spartacus harness next to this repo (or set SPARTACUS_HOME)
git clone https://github.com/sahiljoshi515/Spartacus.git ../Spartacus

# 2. Gemini key, read by Spartacus
mkdir -p ~/.config/spartacus && echo 'GEMINI_API_KEY=<your key>' > ~/.config/spartacus/env && chmod 600 ~/.config/spartacus/env

# 3. Offline evaluation, no API calls (~75 s): writes results/offline/
python3 offline_eval.py

# 4. Live runs: 4 configs x 8 datasets on every task (the tables above used the first 3 tasks)
LIMIT=70 sh run_all.sh
#    one dataset/config:  python3 run_eval.py --dataset tickets --config both

# 5. Four-config table and plots: writes results/summary.md and results/live_*.png
python3 summarize.py
```
