# memory

Decoupled KV memory tier of Evolving Infra (`evolving_infra/memory/`), bridged with zero
duplication to `decoupled_engine.srt.mem_cache` via `__path__` and canonical module aliasing.

- **Shared L2 is always on.** Never disable Mooncake Shared L2 or host write-through/load-back
  on prefill workers. Static DP-attention decode workers use Decode delta-only output sharing
  (`SGLANG_DECODE_DELTA_ONLY_OFFLOAD=1` under Mooncake L2) or `--disable-peer-kv` to avoid
  GIL contention on decode steps.
- **Standalone segments live outside engine GILs.** `evolving_infra.memory.segment` (also
  reachable via `evolving_infra.launch.mooncake_segment`) mounts NUMA-local pinned DRAM
  segments to `mooncake_master` on every node. Keep `MC_MAX_MR_SIZE=4GiB` for Linux 6.17
  RDMA MR safety.
- **SWA & soft-pin invariants.** DeepSeek-V4.1 skips 5.7 MB/page SWA in Mooncake L2
  (`SGLANG_MOONCAKE_LINKER_SKIP_SWA=1`) and replays 1 trailing SWA page on L2 hits while
  keeping exact L1 SWA; shared trie roots are soft-pinned so two-pass eviction drops
  ephemeral leaves first.
- **Keep module identity canonical.** Do not duplicate files under
  `evolving_infra/engine/decoupled_engine/srt/mem_cache/`; edit only under
  `evolving_infra/memory/`.

Tests: `pytest -q tests/engine/test_memory_engine_v2.py tests/engine/test_swa_branch_replay.py tests/engine/test_kv_session_retention.py`.
