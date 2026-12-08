# Qwen4 agent adapter benchmark

Stock Qwen4-35B-A3B and two LoRA adapters ran 12 short coding-agent jobs with Hermes Agent's real
system prompt and tools on one NVIDIA GB10. With the [rdsm-rl](https://huggingface.co/rdsm/qwen4_hermes_tune-qwen4-35b-a3b-rl-lora)
adapter, Qwen4 passed all 120 runs at both high and low effort and wrote 38 to 50% fewer output tokens
than stock at the same effort. The [harness-hub](https://huggingface.co/harness-hub/Qwen4-35B-A3B-hermes-adapted-xhigh-preview)
adapter at xhigh passed every run but was slower than stock on 11 of the 12 jobs. The write-up is
[Making Qwen4-35B-A3B a faster coding agent with LoRA adapters](https://runtimenotes.com/blog/making-qwen4-35b-a3b-a-faster-coding-agent-with-lora-adapters/).

## Results

| Metric | Stock, high | rdsm-rl, high | Stock, low | rdsm-rl, low |
|---|---:|---:|---:|---:|
| Passed | 120/120 | 120/120 | 120/120 | 120/120 |
| Faster than stock at the same effort | | 11/12 jobs | | 9/12 jobs |
| Thinking tokens | 141,777 | 49,519 | 119,540 | 40,100 |
| Total output tokens | 269,268 | 167,934 | 239,621 | 134,257 |
| Median wall time | 21 s | 17 s | 20 s | 16 s |
| P90 wall time | 77 s | 47 s | 86 s | 38 s |

harness-hub at xhigh ran 5 times per job and passed 60/60. Against stock at high effort over the same
5 runs per job, it was faster on 1 of the 12 jobs and wrote 23% more output tokens.

MTP speculative decoding stayed on for every model. Its acceptance rate was 81% for stock, 79% for
rdsm-rl and 75% for harness-hub.

## Files

| File | What it does |
|---|---|
| [`qh1.py`](qh1.py) | The 12 jobs and their graders, with a minimal agent loop. `--selftest` checks every grader against a reference and a known-wrong answer |
| [`qh2.py`](qh2.py) | The benchmark: Hermes prompt replay, emulated Hermes tools, interleaved runs, the first-turn probe and the analysis. `--selftest` and `--smoke` need no GPU |
| [`capture_hermes_prompt.py`](capture_hermes_prompt.py) | Records the system prompt and tools your own Hermes Agent sends, through a local stub |
| [`run-qwen4-adapters.sh`](run-qwen4-adapters.sh) | Test server: the [Qwen4 recipe](../../vllm/qwen4-35b-a3b.sh) with LoRA enabled, listening on localhost only |
| [`run-bench.sh`](run-bench.sh) | Runs the main benchmark, the validity check and the probe under nohup |
| [`run-stock-low.sh`](run-stock-low.sh) | Runs stock at low effort on the same setup, then restores the production servers |
| [`mtp_lora_check.py`](mtp_lora_check.py) | Checks that MTP drafting works and stays lossless with each adapter loaded |
| [`results/runs.csv`](results/runs.csv) | One row per run: model, effort, job, rep, pass, wall time, turns, tool calls and token counts |
| [`results/first-turn-probe.csv`](results/first-turn-probe.csv) | 200 first-turn requests per model on one job, with whether each called a tool |

## The jobs

Every job runs in a container without network access and is graded by code, with no model as judge.

| Job | Kind | Graded by |
|---|---|---|
| fix-inventory-sync | bug fix across several files | the repo's test suite |
| fix-config-merge | bug fix | the repo's test suite |
| fix-queue-retry | bug fix | the repo's test suite |
| fix-log-rotation | bug fix | the repo's test suite |
| impl-rate-limiter | feature from a README spec | hidden tests the agent never sees |
| impl-cache-ttl | feature from a README spec | hidden tests the agent never sees |
| refactor-add-validation | refactor | old tests plus new tests |
| refactor-extract-class | refactor | old tests plus new tests |
| report-vendor-audit | search a mock vendor database and export a report | required facts present and look-alike vendors absent |
| statebook-workflow | move documents through a mock approval workflow | final states and the order of the transitions |
| fix-and-extend | fix a bug and add a feature in one file | old tests plus new tests |
| migrate-and-test | change a data format and every reader of it | behaviour tests plus format tests |

Grading restores the original test files before it runs them, so an agent can't pass by editing the
tests. Files the agent writes under `tests/` are dropped before grading.

## How a run works

- The runner replays the system prompt and the 25 tool schemas captured from Hermes Agent. Hermes's
  file and terminal tools act on the job's files in a container without network access. Its other
  tools answer that they aren't available here.
- Requests carry `reasoning_effort` and no output cap, the way Hermes sends them.
- When a model returns an empty reply, the runner follows Hermes's own recovery: one nudge after a
  tool call, then up to two re-prompts and three retries.
- For each job, every model runs back to back in a rotating order with the same sampling seed.
- A run is invalid if the server log shows any other client or more than one request running during
  it. Invalid runs are redone before the analysis.
- An adapter passes the acceptance rule if it is faster than stock on at least 9 of the 12 jobs, writes
  at least 15% fewer output tokens and fails no job that stock passes on every run.

## Running it

The test server needs the overlays from the [Qwen4 recipe](../../vllm/qwen4-overlay/README.md) and the
API key in `$HOME/ailab/vllm/env`, as the recipe does. The graders need Docker and the
`python:3.12-slim` image.

1. Download the adapters to `$HOME/models/adapters/rdsm` and `$HOME/models/adapters/harness-hub`:

   ```bash
   hf download rdsm/qwen4_hermes_tune-qwen4-35b-a3b-rl-lora --local-dir "$HOME/models/adapters/rdsm"
   hf download harness-hub/Qwen4-35B-A3B-hermes-adapted-xhigh-preview --local-dir "$HOME/models/adapters/harness-hub"
   ```

2. Capture your Hermes prompt with the steps at the top of `capture_hermes_prompt.py`. That writes
   `hermes_prompt.json` next to `qh2.py`.
3. Check the graders and the runner:

   ```bash
   python3 -I qh2.py --selftest
   python3 -I qh2.py --smoke
   ```

4. Stop both production servers, start the test server and run the benchmark:

   ```bash
   docker stop vllm-qwen4 vllm-qwen38-27b
   SPEC=mtp ./run-qwen4-adapters.sh
   nohup ./run-bench.sh > run-bench.log 2>&1 &
   ```

   The report lands in `results/run/report.md`.
5. Check MTP with the adapters on the running test server:

   ```bash
   VLLM_API_KEY=$(grep '^VLLM_API_KEY=' "$HOME/ailab/vllm/env" | cut -d= -f2-) \
     python3 -I mtp_lora_check.py http://127.0.0.1:8001 qwen4-35b-a3b rdsm-rl harness-hub
   ```

6. Restore production with `docker stop vllm-qwen4-r`, `PROFILE=mtp ../../vllm/qwen4-35b-a3b.sh` and
   `docker start vllm-qwen38-27b`.

`run-stock-low.sh` does steps 4 and 6 by itself for the stock low-effort run.
