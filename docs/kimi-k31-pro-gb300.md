# Evolving Infra x FlashStates: serving Kimi K3.1 Pro on 48x GB300 GPUs

The [47.6 min video comparison](https://github.com/user-attachments/assets/2e64bcb3-4204-4a76-b0e8-147630858e33) shows **2.69× SLO goodput** and **1.50× total throughput** versus SGLang + Dynamo over the shared scoring window. The full 55-minute benchmark gives **2.74× SLO goodput** and **1.50× total throughput**. The two windows use the same underlying runs.

Both systems replayed the same AgentX workload with **400 concurrent coding agents** on 48 serving GPUs, with 16 for prefill and 32 for decode. All configurations used **simulated acceptance length 4.05** to control the amount of speculative work. These research measurements do not establish natural DFlash2 acceptance, numerical correctness or the performance of the release image.

For deployment, follow the [Kimi K3.1 Pro launch guide](../skills/launch-kimi-k31-pro-gb300/SKILL.md).

## Video comparison · 47.6 min

The two runs at the FlashStates step covered 93.38% and 86.56% of the planned 55 minutes. We used the first 47.6 minutes of every run so all six configurations cover the same duration. The FlashStates row is a partial-window estimate.

| Cumulative configuration | Throughput (tok/s/GPU) | SLO goodput (tok/s/GPU) | Meeting SLO (req/s) | P90 interactivity (tok/s/user) | Mean TTFT (s) | Mean E2E (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SGLang + Dynamo | 28,480.70 (1.000×) | 14,568.92 (1.000×) | 5.04 | 130.5 | 21.92 | 29.17 |
| + Distributed KV Pool | 30,187.07 (1.060×) | 16,406.61 (1.126×) | 6.19 | 120.0 | 18.73 | 26.26 |
| + FlashStates | 36,281.99 (1.274×) | 27,766.79 (1.906×) | 10.01 | 113.0 | 10.38 | 18.33 |
| + Evolving Infra’s Decode Scheduling | 36,277.88 (1.274×) | 30,977.84 (2.126×) | 10.71 | 122.6 | 10.93 | 18.57 |
| + Evolving Infra’s Prefill Scheduling | 37,712.67 (1.324×) | 33,694.28 (2.313×) | 11.79 | 120.5 | 9.05 | 16.76 |
| + Runtime Pipelining & Kernel Optimizations | 42,795.96 (1.503×) | 39,127.24 (2.686×) | 13.82 | 124.5 | 4.28 | 11.88 |

The video’s **2.74×** figure for requests meeting the SLO compares 13.82 with 5.04 requests per second. Token goodput weights those requests by their length, giving **2.69×**. Mean time to first token fell by 80.5% and mean end-to-end latency fell by 59.3%. P90 interactivity fell by 4.6%.

## Full benchmark · 55 min

Only runs with a complete scoring window appear here. The step that adds FlashStates alone has no complete result. All later configurations include FlashStates.

| Cumulative configuration | Throughput (tok/s/GPU) | SLO goodput (tok/s/GPU) | Meeting SLO (req/s) | P90 interactivity (tok/s/user) | Mean TTFT (s) | Mean E2E (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SGLang + Dynamo | 29,088.96 (1.000×) | 14,667.98 (1.000×) | 4.99 | 128.9 | 21.92 | 29.22 |
| + Distributed KV Pool | 29,996.68 (1.031×) | 15,349.48 (1.046×) | 5.75 | 122.2 | 20.36 | 27.86 |
| + Evolving Infra’s Decode Scheduling | 37,153.75 (1.277×) | 31,736.72 (2.164×) | 10.66 | 122.9 | 11.00 | 18.73 |
| + Evolving Infra’s Prefill Scheduling | 38,352.25 (1.318×) | 34,274.10 (2.337×) | 11.69 | 121.3 | 9.37 | 17.13 |
| + Runtime Pipelining & Kernel Optimizations | 43,641.50 (1.500×) | 40,148.41 (2.737×) | 13.78 | 125.0 | 4.11 | 11.78 |

On the full window, the share of successful requests meeting both latency targets rose from 49.68% to 91.34%. P90 interactivity fell by 3.1%. The baseline recorded 33,125 successful requests and 56 failures. The two full-stack runs recorded 49,705 and 49,848 successes, with 13 and 18 failures respectively.

## Data and scoring

- **Source.** Both tables use the AgentX client request records and the corresponding replay scores for the same eight runs. Scoring starts at the first profiling request after warm-up. A request counts if it finishes successfully before the end of the selected window.
- **Aggregation.** We compute each metric per run, then average the two full-stack runs equally. The video uses the same averaging rule for the two partial FlashStates runs. Each remaining row uses a single run. Ratios use unrounded values and the baseline from the same window.
- **Throughput** counts input tokens, including cache hits, plus generated tokens. We divide by the window duration and 48 serving GPUs.
- **SLO goodput** uses the same denominator and counts tokens only on requests with time to first token (TTFT) ≤ 5 seconds and time per output token (TPOT) ≤ 20 milliseconds. For outputs longer than one token, TPOT is the client’s end-to-end time minus TTFT, divided by the number of tokens after the first. The scorer applies only the TTFT bound when there is no subsequent token. The thresholds define this benchmark’s service-level objective.
- **P90 interactivity** is the 10th percentile of per-request decode speed. About 90% of measured requests decode at or above this rate. Speed is the reciprocal of TPOT for requests with at least two streamed chunks and positive decode time.
- **Latency** is measured at the client from request send to the first token (TTFT) or to completion (E2E). The means cover successful requests, including those that miss the SLO.

Each row adds to the preceding stack. The distributed KV pool step also introduces the serving runtime and local unified memory. The final step combines runtime pipelining and kernel optimizations. Differences between rows therefore describe these combinations.

## Normal serving probe

Use a fresh, idle deployment of the normal preset. This check sends one request
through the router and reads metrics from the decode leader. Run it on a client
with direct access to both endpoints. Start in the pinned release checkout.
Export `WORK_DIR` and `HOSTS` from the server launch. Preserve the comma-separated
host order: the two TP8 prefill workers each use two hosts, so the fifth host
leads TP32 decode. Wait for `READY` before running the client.

The preset reports acceptance every 10 decode iterations. Generated tokens
and decode iterations count different things. A short answer can finish
before the first report. The request below asks for a longer answer with a
640-token limit. The actual length depends on when the model stops.

```bash
python3 -IB - <<'PY'
import json
import os
import sys
import urllib.request as http
from pathlib import Path

sys.path.insert(0, str(Path("benchmarks/k31_pro").resolve(strict=True)))
import verify_k31_correctness as v

http.install_opener(http.build_opener(http.ProxyHandler({})))
router = (Path(os.environ["WORK_DIR"]) / "READY").read_text().strip().rstrip("/")
hosts = os.environ["HOSTS"].split(",")
if len(hosts) != 12 or len(set(hosts)) != 12:
    sys.exit("Expected 12 distinct hosts in launch order")
decode = f"http://{hosts[4]}:30000"
with http.urlopen(router + "/readiness", timeout=15) as r:
    if r.status != 200:
        sys.exit("Router is not ready")

before = v.run_gate2_natural_dflash(decode).details
if before.get("spec_accept_length_active_samples"):
    sys.exit("Use a fresh allocation without prior acceptance samples")
response = v._http_json(router + "/v1/chat/completions", payload={
    "model": "moonshotai/Kimi-K3.1-Pro",
    "messages": [{"role": "user", "content":
        "Write a numbered checklist of 40 distinct steps for testing a web service. "
        "Give each step one complete sentence explaining how to check the result."}],
    "temperature": 0.0,
    "max_tokens": 640,
    "chat_template_kwargs": {"thinking": False, "enable_thinking": False},
}, timeout_s=180)
count = response["usage"]["completion_tokens"]
if count <= 0 or not (response["choices"][0]["message"].get("content") or "").strip():
    sys.exit("No generated response")
gate = v.run_gate2_natural_dflash(decode)
data = gate.details
print(json.dumps({"completion_tokens": count, "gate2": gate.passed, **data}))
if not gate.passed:
    sys.exit("; ".join(gate.errors))
for key in ("decode_graph_passes", "dflash_draft_graph_passes"):
    if data[key] <= (before.get(key) or 0):
        sys.exit(f"No new {key}")
for key in ("decode_eager_passes", "dflash_draft_eager_passes"):
    if data.get(key) != 0:
        sys.exit(f"Missing or nonzero {key}")
PY
```

Record the client exit code. The release verifier checks for natural DFlash2,
a mean acceptance length of at least 1.05 across positive samples, graph
execution and explicit evidence for active series. The client also checks
that both graph counters advanced and that both eager counts are present and
zero. A missing dedicated fallback counter stays unknown. If acceptance
samples are all zero, check the decode worker's reporting interval and logs
before interpreting the result. Keep the failed probe in the report.

## Cross-worker recovery

Run the [packaged recovery check](https://github.com/Weili-0234/EvolvingInfra/blob/c4846f68d0f67f9cc1485bf47261f288061529b6/benchmarks/k31_pro/README.md#live-test-on-a-fresh-allocation)
separately. Use the exact weights and tokenizer for the reference. Preserve
the exit code, the verifier's `all_passed` and `unverified_checks`, and each
gate in `$WORK_DIR/3gate_correctness_report.json`. The wrapper returns a
failure if any gate fails. An isolated pass for recovery does not imply
that the full command passed.

| Check | Evidence to record |
| --- | --- |
| TP8 comparison | Each trace, shared prefix length and log-probability difference. Keep this cross-layout diagnostic separate from same-layout accuracy validation. |
| Natural DFlash2 | Active acceptance samples and target and draft graph and eager counters. Keep missing counters distinct from measured zeros. |
| Generated suffix | Turn one uses P0. Match decode's publication to P1's subsequent KV and KDA reads by request, page range and rank. Confirm the restored prefix extends past the original prompt. |

Check the order of events in the worker logs. If the follow-up arrived before
publication, report that timing and leave recovery unconfirmed for that turn.
A positive master GET delta alone cannot identify a reader. Confirm P1's
external linker delta and both reader ranks' restore records. Compare the
recovered continuation with a fresh request whose cached token count is zero.
Report token agreement and log-probability differences separately.
