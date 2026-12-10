---
name: launch-dsv41-flash-gb300
description: Launch and verify DeepSeek-V4.1-Flash on NVIDIA GB300 NVL72 nodes with Unified Shared L2 (Mooncake GPUDirect RDMA), Symmetric P:D (`5P:7D`, `6P:6D`, `7P:5D`), and SpecPilot DSpark speculative decoding. Use when asked to launch, serve, configure, or reproduce DeepSeek-V4.1-Flash on GB300 GPUs. Not for other models or non-GB300 clusters; use `deploy-stack`. Not for debugging a failed run; use `diagnose-run`.
---

# Launch DeepSeek-V4.1-Flash on GB300 NVL72

Bring up a DeepSeek-V4.1-Flash (FP4) serving cluster on 4-GPU GB300 NVL72 nodes (12-node / 48-GPU production rack, or a smaller 3-node sanity bring-up) with Mooncake Shared L2, node-scoped symmetric P/D placement (zero cross-node weight movement), Prefill-Time Router v2, and DSpark speculative decoding, then verify health and output correctness.

## Scope

- **Reads**: `examples/gb300/`, `evolving_infra/launch/`, `evolving_infra/memory/`, `docs/`: the GB300 V4.1 configs, launcher, Mooncake Shared L2 layout, and configuration reference.
- **Writes**: optional split overlay YAML under `examples/gb300/` (when combining `examples/gb300/v41-flash-memv2.yaml` with a non-1:1 split such as `7P:5D` or `5P:7D`), the Slurm batch script, and the run work directory (`--work-dir`).
- **Never changes**: `evolving_infra/engine/`, `evolving_infra/router/`, `evolving_infra/planner/`, `evolving_infra/memory/`: launching does not require engine or router edits. If a launch fails due to a bug, stop and switch to [`diagnose-run`](../diagnose-run/SKILL.md).
- **Outside the repository**: starts multi-node GPU processes or submits a Slurm job (12 GB300 nodes / 48 GPUs for full scale, or 3 nodes / 12 GPUs for smoke validation). Confirm the hosts, Slurm account, and wall-time budget with the owner first.

## Inputs

- Path to the DeepSeek-V4.1-Flash checkpoint on shared storage, mounted at the same path on every node (the configs default to `/models/DeepSeek-V4.1-Flash`).
- Target GB300 hosts (12 nodes on one NVL72 rack for full 48-GPU deployment, or 3 nodes for smoke validation), plus Slurm account, partition, and container image path (if using Slurm + Pyxis). Ask the owner for any missing value; do not guess host names or accounts.
- Target concurrency regime or P/D split (`5P:7D`, `6P:6D`, or `7P:5D`) and whether Mooncake Shared L2 should be enabled (recommended ON for production and multi-turn agent workloads).
- Never ask for tokens, SSH keys, or passwords; the person authenticates outside the session.

## Steps

### 1. Check the GB300 NVL72 hosts, RDMA fabric, and container

Run on one allocated GB300 node (inside the runtime image when using containers) before launching the full rack:

```bash
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
ls /sys/class/infiniband 2>/dev/null
free -g
command -v evolving-infra sgl-router mooncake_master
```

All nodes must be on the same NVL72 rack / InfiniBand fabric (`--segment=12` under Slurm when available), with 4 GB300 GPUs per host, working InfiniBand HCAs, and `>= 900 GiB` host RAM per node (`5.47 TB` Shared L2 reserves `320 GiB` on head node 0 and `480 GiB` per node on nodes `1..11`). Confirm `evolving-infra`, `sgl-router`, and `mooncake_master` are on `PATH`.

**Check**: 4 GB300 GPUs and active InfiniBand devices appear, `free -g` shows enough RAM for the configured Mooncake segments plus host Engram tables (~`204 GiB`/node), and all three binaries resolve cleanly. If any node lacks RDMA or has a degraded IB HCA, exclude that node before launching.

### 2. Pick the GB300 DeepSeek-V4.1-Flash config and P/D split

Every V4.1 GB300 config inherits the lossless engine defaults in [`examples/gb300/v41-flash.yaml`](../../examples/gb300/v41-flash.yaml) (DP4 attention + EP4 node-scoped MegaMoE, host Engram tables freeing 51 GB/GPU VRAM, 16K breakable prefill CUDA graphs, async Copy-Engine host flush, and SpecPilot `INPLACE_MARKOV_W2`, `DRAFT_PINNED_RING`, `RP_TOPT_FINE_BUCKETS`).

Choose the config matching the workload regime on 12 GB300 nodes (48 GPUs):

| Regime | Recommended Split | Base Config | Key Characteristics |
|---|---|---|---|
| Low / mid concurrency (`c=3072–4096`) or decode-heavy | `5P:7D` (5×EP4 P, 1×EP28 D) | [`examples/gb300/v41-flash-5p1d-ep28.yaml`](../../examples/gb300/v41-flash-5p1d-ep28.yaml) | Cuts decode TPOT and E2E latency (`--max-running-requests=3584`, `--cuda-graph-max-bs-decode=128`) |
| Balanced (`c=5120–6144`) with Shared L2 | `6P:6D` (6×EP4 P, 1×EP24 D) | [`examples/gb300/v41-flash-memv2.yaml`](../../examples/gb300/v41-flash-memv2.yaml) | Enables 5.47 TB Mooncake GPUDirect RDMA Shared L2, `-57%` SWA skip, root soft-pinning, and zero-sync Decode Delta offload |
| High concurrency (`c=6144–7680`) or prefill-heavy | `7P:5D` (7×EP4 P, 1×EP20 D) | [`examples/gb300/v41-flash-7p1d-ep20.yaml`](../../examples/gb300/v41-flash-7p1d-ep20.yaml) | Scales uncached prefill capacity and holds `>97%` strict SLO (`TTFT ≤ 5s, TPOT ≤ 40ms`) |

To combine **Unified Shared L2 (`v41-flash-memv2.yaml`)** with an asymmetric `7P:5D` or `5P:7D` split, write a small overlay YAML (for example `examples/gb300/v41-flash-7p1d-ep20-memv2.yaml`) inheriting `v41-flash-memv2.yaml`:

```yaml
base: v41-flash-memv2.yaml
prefill_workers: 7
roles:
  decode:
    hosts_per_worker: 5
    engine_args:
      - --ep-size=20
      - --max-running-requests=4480
      - --cuda-graph-max-bs-decode=224
      - --chunked-prefill-size=61440
      - --detokenizer-worker-num=20
    remote_frontends: {hosts: [1, 2, 3, 4, 5, 6], workers: 10, port: 30500}
```

For `5P:7D` + Shared L2, copy the decode block from [`examples/gb300/v41-flash-5p1d-ep28.yaml`](../../examples/gb300/v41-flash-5p1d-ep28.yaml) onto `base: v41-flash-memv2.yaml` (and optionally set `--speculative-dspark-block-size=6` symmetrically at top-level `engine_args` for extra low-concurrency TPOT/E2E gains).

**Check**: dry-run config resolution (`python3 -c "from evolving_infra.launch.config import load_config; print(load_config('<config.yaml>').keys())"`) succeeds with no YAML or `base:` errors, and `--cuda-graph-max-bs-decode` equals `max_running_requests / ep_size`.

### 3. Launch the 12-node stack

Run `evolving-infra serve` identically on all 12 hosts (either directly inside the container on each host, or via one `srun` step spanning all 12 nodes). Pass `--model-path` if the checkpoint is not mounted at `/models/DeepSeek-V4.1-Flash`, and run **without** `--planner` when using the static node-scoped EP20/24/28 layouts:

```bash
evolving-infra serve \
  --config examples/gb300/v41-flash-memv2.yaml \
  --model-path <model_dir> \
  --hosts <node0>,<node1>,...,<node11> \
  --work-dir <work_dir>
```

Node 0 (`<node0>`) automatically launches `mooncake_master` (`:50051`, metrics `:50052`), the KV directory (`indexer`), the `frontend`, the Rust `sgl-router`, and prefill worker 0; nodes `1..11` mount their Mooncake L2 segments and join their prefill or multi-node decode worker.

Under Slurm + Pyxis, launch all 12 nodes in one `srun` step:

```bash
HOSTS=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | paste -sd,)
srun --nodes=12 --ntasks-per-node=1 \
  --container-image=<image> \
  --container-mounts=<model_dir>:/models/DeepSeek-V4.1-Flash,<work_dir>:<work_dir> \
  evolving-infra serve \
    --config examples/gb300/v41-flash-memv2.yaml \
    --hosts "$HOSTS" \
    --work-dir <work_dir>
```

**Check**: `<work_dir>/<node0>/logs/` shows `ready` from the launcher, `mooncake_master` reports all 12 host segments mounted (`48/48` clients alive once workers register), and `curl -sf http://<node0>:8000/health` returns HTTP 200.

### 4. Verify correctness, Shared L2 health, and latency

Send a live completion request to the router on `<node0>` and inspect Mooncake Shared L2 and engine health:

```bash
curl -sf http://<node0>:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "deepseek-v4.1-flash",
    "messages": [{"role": "user", "content": "Write a 3-line Python function to compute Fibonacci numbers."}],
    "max_tokens": 64,
    "temperature": 0.0
  }'

curl -sf http://<node0>:50052/metrics | grep -E "mooncake_(segment|evict|key)" | head -n 20
```

Confirm:
1. The chat completion returns valid, coherent output with `usage.completion_tokens > 0` and zero HTTP errors.
2. All 12 host segments are registered on Mooncake `:50052` with `0` evictions and `0` expired leases.
3. Engine logs under `<work_dir>/*/logs/` contain `0` Python tracebacks, `0` CUDA 719 faults, `0` live mid-run DeepGEMM JIT compiles, and `MemAvailable >= 100 GiB` on every host.

**Check**: HTTP 200 completion succeeds, Shared L2 shows 12/12 segments active with 0 faults, and every worker stays healthy.

## Returns

- **Endpoint**: `http://<node0>:8000/v1/chat/completions` (`served_model_name: deepseek-v4.1-flash`).
- **Config and topology**: exact YAML path used, P/D split (`5P:7D`, `6P:6D`, or `7P:5D`), decode EP size (`EP28`, `EP24`, or `EP20`), and Shared L2 pool size (`5.47 TB` on 12 nodes).
- **Verification evidence**: `/health` status, sample completion latency/output check, Mooncake `:50052` active segment count, and log directory path (`<work_dir>`).
- **Owner decisions**: whether to proceed to full benchmark replay via [`run-benchmark`](../run-benchmark/SKILL.md) or tear down the allocation.

## Pitfalls

- **Never enable `--enable-encoder-swa-bounded-replay` on symmetric P/D**: decode workers do not receive the SWA tail under this flag, causing silent token corruption starting at tokens 1–3 with no logged error. Leave it OFF (`--enable-swa-branch-replay` and `--enable-decoder-swa-bounded-replay` stay ON by default and are verified exact).
- **Keep `--cuda-graph-max-bs-decode` equal to `max_running_requests / ep_size`**: setting `cuda-graph-max-bs-decode` smaller than per-rank decode batch size triggers eager-mode fallback cliffs under high concurrency.
- **Avoid port 9003 for Mooncake metrics**: `v41-flash-memv2.yaml` sets `metrics_port: 50052` to prevent colliding with worker 0's DP2 ReaderPlane port.
- **Keep `client_ttl: 600` and `default_kv_lease_ttl: 60000` on Mooncake master**: the 10 s / 5 s defaults cause false segment expirations and `LEASE_EXPIRED` decode recomputes under `7P:5D` load (~55M keys).
- **Match `speculative-dspark-block-size` symmetrically across P and D**: when using `γ=6`, set `--speculative-dspark-block-size=6` at top-level `engine_args` so both prefill and decode agree on draft block geometry.
- **Long-running 8-node (32-GPU) runs with smaller L2 (`~3.6 TB`)**: lower `SGLANG_MOONCAKE_SOFT_PIN_MAX_DEPTH_TOKENS` (e.g. `8192`) and `eviction_ratio` (`0.015`) so soft-pinned keys stay well below the `85%` watermark during multi-hour runs.
