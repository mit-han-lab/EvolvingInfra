# GLM-5.2 on GB300

The paper's Claude Code experiment: GLM-5.2 (NVFP4) on nine 4-GPU GB300 nodes, one TP4 worker
per node, EAGLE speculative decoding, the planner changing the P/D split while serving.

| | |
|---|---|
| Nodes | 9 × GB300 (4 GPUs each), one RDMA network |
| Workers | 9 × TP4, starting as 6P3D |
| Workload | Claude Code traces, 126 concurrent tasks, 5400 s; scored on [1800 s, 5400 s) |
| Config | [`glm52.yaml`](glm52.yaml) |

## Prerequisites

- The runtime image ([`docker/`](../../docker/README.md)) and GLM-5.2-NVFP4 at the same path on
  every node (`/models/GLM-5.2-NVFP4` in the config).
- For [`slurm/submit.py`](../slurm/submit.py): Slurm with [Pyxis](https://github.com/NVIDIA/pyxis).

## Run it with Slurm

```bash
python examples/slurm/submit.py --config examples/gb300/glm52.yaml \
  --account <account> --partition <partition> --image <image>
```

The job starts `evolving-infra serve` on every node, waits until the router is ready, downloads
the workload from [Hugging Face](https://huggingface.co/datasets/crmsndu/evolving-infra-traces),
replays it and writes `runs/<job id>/score.json`. Each node's logs are in `runs/<job id>/<host>/logs/`,
the planner's decisions in `runs/<job id>/<first host>/planner/role-decisions.jsonl`.

## Run it without Slurm

Run the same command on all nine nodes, inside the image:

```bash
evolving-infra serve --config examples/gb300/glm52.yaml --hosts <node0>,<node1>,...,<node8> \
  --planner --prefill-workers 6
```

Each node finds itself in `--hosts`. The first one also runs the KV directory, the frontend, the router and the planner. When it prints
`ready`, replay the workload from it as in [benchmarks/replay](../../benchmarks/replay/README.md)
and score it with `benchmarks/replay/score.py <dir> --skip-s 1800 --window-s 3600`.

## DeepSeek-V4.1-Flash

[`v41-flash.yaml`](v41-flash.yaml) serves DeepSeek-V4.1-Flash with one worker per 4-GPU node:
DP attention over the node's 4 GPUs, experts over the same 4 GPUs (EP4, DeepGEMM Mega MoE),
DSpark speculative decoding with 5 drafts, and DeepSeek's EPLB values for each starting role
(`roles`). A decode worker writes a finished request's KV through to its host tier with SM
kernels (`SGLANG_HICACHE_WRITE_BACK_SM_COPY`): the staged copy-engine path issues one copy per
small page of the DSv4 pools on the scheduler thread, which every DP rank of the worker waits
for. That write-through is a whole prompt's KV. Each pass sends at most 32 MiB of it
(`SGLANG_HICACHE_WRITE_PACE_BYTES`), and each pass keeps host-tier room ahead of it
(`SGLANG_HICACHE_HOST_HEADROOM_TOKENS`), so no rank's step carries a whole copy or its host-tier
eviction. The finished request's release itself (its prompt's tree insert and backup) runs right
after the next launch, at most 128 K prompt tokens of releases a pass
(`SGLANG_FINISH_RELEASE_TOKENS_PER_PASS`), not between the forward's wait and that launch. A new
request's import admission runs there too, once a pass, not at its arrival
(`SGLANG_SYMMETRIC_ADMIT_AFTER_LAUNCH`). The releases, the host-tier top-up and the pacing run only
while the rank is still ahead of its GPU (`SGLANG_FLUSH_SLACK_MAX_HOLD`). They share 3 ms a pass with the import
admission, so they do not pile up on one rank after one launch (`SGLANG_POST_LAUNCH_BUDGET_MS`). A decode worker also gathers each decode pass's DP-attention sync rows one pass ahead
(`SGLANG_DP_SYNC_AHEAD`), so no rank's launch waits for another rank's import or finish work;
prefill workers keep the per-pass sync. Every node keeps the Engram tables in its host memory,
sharded over its 4 GPUs, in either role ([DeepSeek-V4.1 Engram tables](../../docs/configuration.md#deepseek-v41-engram-tables)), so
their 51 GB per GPU go to the KV cache. A prefill worker reads an exported chunk's page ids and
generations on a copy-engine side stream (`SGLANG_SYMMETRIC_PUBLISH_ASYNC_READBACK`), so its
scheduler thread does not wait for the forward it has just launched. It writes each chunk's KV
through to its host tier as a decode worker writes a finished request's: SM kernels, at most
32 MiB a pass, host-tier room kept ahead, only while the rank is ahead of its GPU (the staged path
took ~100 ms of the scheduler thread a pass, right after the launch).
[`v41-flash-6p6d-ep4.yaml`](v41-flash-6p6d-ep4.yaml) is a static split on 12 nodes,
6 prefill and 6 decode workers, with the EOS masked for trace replay. Its engines log a
`ReqTimeStats` line per finished request: on a prefill worker the request's prefill leg ends
when its prefill completes, so its entry time plus its queue and forward durations is the time
to the first token at prefill completion. Run it without `--planner`:

```bash
evolving-infra serve --config examples/gb300/v41-flash-6p6d-ep4.yaml --hosts <node0>,...,<node11>
```

The router places each prefill leg on one DP rank of a prefill worker with its cost function,
pricing every (worker, DP rank) by its queue, its prefix hit and a fetch from the rank that holds
the prefix (each rank has its own peer KV servicer; [placement](../../docs/placement.md)), with
the token-count wait and no global queue, the copy price and rate measured (`auto`), and a
fetch's time as measured on GB300 with this config under load, in DeepSeek's 12-node layout on
the CC trace (`--fetch-fixed-ms 135`, `--fetch-ms-per-100k-tokens 35`). It
chooses the decode worker at arrival (`--pd-late-decode=off`): late decode choice needs workers
without DP attention. Each worker's DP controller sends a prefill leg to the rank the router
names and places decode legs on its DP ranks
([symmetric P/D, DP attention](../../evolving_infra/engine/decoupled_engine/srt/disaggregation/symmetric/README.md#dp-attention)),
and sends control messages to every DP rank (`--enable-dp-attention-local-control-broadcast`),
so a scheduler pass does not broadcast them over all of the worker's ranks.

[`v41-flash-6p1d-ep24.yaml`](v41-flash-6p1d-ep24.yaml) runs DeepSeek's own layout on the same
12 nodes: 6 prefill workers of one node and one decode worker over the other 6
(`roles.decode.hosts_per_worker: 6`, EP24 with 24 DP-attention ranks). Every node holds the
same 96 experts per GPU in the same rows (`--ep-placement-scope node`). The decode worker
dispatches each expert to one of its 6 copies, plus one extra replica per GPU for the most
loaded experts, so 17 of each GPU's 96 experts are active; a rebalance switches the active
replicas without moving weights ([expert placement over several nodes](../../docs/configuration.md#expert-placement-over-several-nodes)).
Run it without `--planner`:

```bash
evolving-infra serve --config examples/gb300/v41-flash-6p1d-ep24.yaml --hosts <node0>,...,<node11>
```

## On one node

```bash
evolving-infra serve --config examples/gb300/glm52-1node.yaml
```

The node's 4 GPUs become two TP2 workers, one P and one D, and the router listens on port 30900.
[`glm52-1node.yaml`](glm52-1node.yaml) starts from `glm52.yaml` and fits the model at TP2.

## Results

The paper's run of this experiment, scored with `benchmarks/replay/score.py`. Times are
seconds after the replay's first event.

| Window | Split | Requests/s | Prefix hit | TTFT p50 | TTFT p95 | End-to-end mean | Failed |
|---|---|---:|---:|---:|---:|---:|---:|
| [1800, 5400), the score | changes | 5.89 | 96.3 % | 5.0 s | 19.4 s | 12.9 s | 0 |
| [1200, 1800) | 6P3D | 4.91 | 96.6 % | 7.0 s | 28.0 s | 17.9 s | 0 |
| [1937, 3024) | 3P6D | 5.67 | 96.7 % | 5.1 s | 19.5 s | 12.8 s | 0 |
| [3144, 5400) | 4P5D | 6.00 | 96.1 % | 4.9 s | 19.4 s | 12.9 s | 0 |

The planner switched from 6P3D to 3P6D at 1818 s and to 4P5D at 3025 s, and held after that.
In the 6P3D window a request has 4,298 uncached prompt tokens and 1,126 output tokens on
average, and decode takes 7.0 ms per output token (median). The paper's two runs of this
configuration scored 5.89 and 5.76 requests/s on the whole window
([`benchmarks/claude-code`](../../benchmarks/claude-code/README.md)).

The same experiment run from this repository with `slurm/submit.py` scored 5.83 requests/s
on the whole window with no failed request: 4.78 at 6P3D, 5.77 at 3P6D after the switch at
1878 s, and 5.88 at 4P5D after the switch at 3085 s.

The time of the first switch decides the whole-window score. `planner.cold_start_max_wait_secs: 1`
in the config starts the planner's 1800 s of learning with the replay, as in the paper's
runs. With the planner's default, learning starts once the cache-hit share stops rising (the
first minute whose share is at most 0.3 points above the previous minute's; minute 8 in the
126-agent runs), and the first switch comes that much later.
