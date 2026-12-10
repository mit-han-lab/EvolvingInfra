# Memory Engine (`evolving_infra/memory/`)

The decoupled KV memory tier of Evolving Infra: separates cluster-wide KV cache storage
and agent-aware retention from prefill/decode compute workers so any node can switch phases
without losing or stranding cached KV.

## What lives here

| Path | Role |
|---|---|
| `segment.py` | Standalone C++ Mooncake Shared L2 DRAM segment daemon (runs outside engine Python GILs on every P and D node) |
| `storage/mooncake_store/` | `MooncakeDirectLinker` (whole-batch GPUDirect IB RDMA load/offload, SWA skip, soft-pin shared roots, lease retry) and `MooncakeStore` |
| `storage/peer_kv/`, `peer_kv_servicer.py` | Peer host-memory RDMA KV pool (for GLM-5.2 / peer-pull setups without standalone Mooncake segments) |
| `unified_radix_cache.py`, `unified_cache/` | Unified FULL+SWA radix cache, `UnifiedCacheLinker`, SWA branch replay & ΔR != 0 checkpointing, agent branch `SessionRefTracker` and Belady R-weighted `retention_order.py` |
| `pool_host/`, `dsv4_host_dedup.py`, `dsa_host_dedup.py` | Host-memory KV pools with cross-GPU deduplication and NUMA-split allocation |
| `allocator/`, `deepseek_v4_memory_pool.py`, `memory_pool.py` | Device paged/SWA/DSA/DSv4 KV allocators and pools |
| `cpp_utils/` | Native C++ prefix hashing extension (`native_hash.py`) |

## Engine bridge

`evolving_infra/engine/decoupled_engine/srt/mem_cache/__init__.py` points its package
`__path__` directly to `evolving_infra/memory/`, and `evolving_infra/memory/__init__.py`
aliases submodules onto the same `sys.modules` entries when `decoupled_engine` is installed.
There is one physical copy of the code and zero runtime dispatch overhead.
