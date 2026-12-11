# Configuration

Evolving Infra runs the paper's configuration by default. With `--disaggregation-mode symmetric`
on the engines and `--policy symmetric_pd` on the router, every feature below is on unless a flag
says otherwise; set `--symmetric-preset none` (engine) and `--symmetric-pd-preset none` (router)
to take the flags as given, and use the same preset on both sides. Run `sgl-router --help` or
`python -m decoupled_engine.launch_server --help` for every flag.

## Engine (`decoupled_engine.launch_server`)

The engine takes SGLang's server arguments. These are the ones Evolving Infra adds or depends on.

### Required

| Flag | Description |
|---|---|
| `--disaggregation-mode symmetric` | Any worker can run the prefill or the decode leg. |
| `--disaggregation-transfer-backend mooncake` | Move KV between workers with Mooncake over RDMA. |
| `--disaggregation-ib-device JSON` | RDMA device of every GPU, e.g. `{"0": "mlx5_0", ...}`. List all GPUs the worker uses. Peer KV pulls use the same devices. |
| `--disaggregation-bootstrap-port N` | Base port of the worker's KV transfer side channel; it uses two ports per GPU from N, so engines on one node need ranges that do not overlap. Must match the router's `--symmetric-pd-worker`. |
| `--kv-events-config JSON` | Publish KV store and remove events over ZMQ for the KV directory. Under DP attention DP rank r publishes on the endpoint's port + r and replays on the replay endpoint's port + r. |
| `--enable-metrics`, `--enable-cache-report` | Prometheus metrics and per-request cached-token counts. The router and planner read both. |
| `--incremental-streaming-output` | Required by the frontend. |

### On by default in symmetric mode

`--symmetric-preset paper` (the default) turns these on when the flags leave them off, and logs
them in one `Symmetric features:` line at startup.

| Feature | Flags it sets | Default |
|---|---|---|
| Host KV tier | `--enable-hierarchical-cache`, `--hicache-write-policy write_through` | Host tier 4× the GPU cache with host dedup (4.445× with the peer KV servicer, which keeps 10 % for pulls), with host-pool auto-sizing (`--hicache-host-memory-fraction`) off; `--hicache-ratio` sets it. Without host dedup (DP attention, several nodes) auto-sizing picks the ratio, at most `--hicache-ratio`, so the host pools fit the fraction of host memory; for DeepSeek-V4 from the device bytes of the page state its host tier mirrors |
| Host dedup | `--enable-dsa-hicache-host-dedup` (GLM-5.2), `--enable-mla-hicache-host-dedup` (Kimi-K2.6), `--enable-dsv4-hicache-host-dedup` (DeepSeek-V4) | The model's attention kind, on single-node TP. Each node stores a host page once instead of once per GPU |
| Peer KV pulls | `--enable-peer-kv-servicer`, `--hicache-storage-backend dynamic` with the peer KV backend | On when `--disaggregation-ib-device` is set (not with pipeline or context parallelism, or with data-parallel replicas without DP attention). A servicer per GPU listens on `--peer-kv-servicer-port` (default 18100) plus its TP rank; give each engine on a node its own range. Under DP attention each DP rank has its own servicer and host tier: DP rank r's attention-TP rank i is TP rank r × (attention TP size) + i, on whichever node of the worker it runs. A pull hint names the owner DP rank's port and the reader adds its own attention-TP rank. Under DP attention a reader takes a pull only of the full KV (a full-KV-only cache, or SWA branch replay) and drops other hints. Every servicer keeps a pin reserve out of its host tier's free pages: `--peer-kv-servicer-reserve-ratio-kv` (10 % of the KV-anchor pages) and `--peer-kv-servicer-reserve-ratio-swa` (2 % of the SWA pages); host-pool auto-sizing does not add memory for it. `--disable-peer-kv` keeps both parts off. The launcher gives it to a decode worker with DP attention in a static split (no planner, no decode host return): it never prefills a P-leg, no pull reads it, and its lockstep ranks would each do the servicer's work |
| Late decode choice | `--disaggregation-late-d choose`, `--disaggregation-late-d-lead-mode need`, `--disaggregation-late-d-allocation-trigger first_chunk` | The router-link port is a free port, reported in `/server_info` |
| Prefill work snapshot | `--enable-prefill-work-snapshot` | Read by the router's cost function |
| KV session retention | `--enable-kv-session-retention` | On models with a FULL-only cache tree and on DeepSeek-V4: GLM-5.2, Kimi-K2.6, DeepSeek-V4-Flash. Without it the engine ignores the router's session tags |

### Other flags

| Flag | Description |
|---|---|
| `--sched-trace-dir DIR` | Write scheduler step traces for the [planner](dynamic-pd.md). |
| `--hicache-ratio R` | Host tier size as a multiple of the GPU cache. |
| `--enable-swa-branch-replay`, `--no-enable-swa-branch-replay` | DeepSeek-V4.1 prefix reuse at a branch inside an earlier prompt. The radix tree keeps a prompt's SWA (sliding-window) KV only at its tail and at its own branch point, and a hit must end at a cached SWA window. When a prompt's cached full KV runs past that window, the match reuses the full KV up to one window, rounded up to pages, before its end (256 tokens at window 128 and page 256), on the GPU or loaded from the host tier; the request recomputes the rest from an empty window (no prefill attention path, paged or sparse, reads SWA below its first recomputed row) and caches its window at the branch point for the next request, on the tree's own full KV there, which the request holds on the GPU until then (loaded from the host tier with its reused prefix when needed). Without it the hit backs off to the last cached window, often to 0. `cached_tokens` counts the reused tokens only. Not numerically equivalent to full prefill. On by default for DeepSeek-V4.1 with paged SWA on CUDA, except on a PD decode server, with context parallelism, `--dsv4-attn-backend trtllm` or `--enable-encoder-swa-bounded-replay`. The server can report it on while the radix cache keeps it off and logs why: with the Rust TreeCore, `--dsv4-uniform-cache-lifecycle`, `--enable-session-radix-cache` or `--enable-unified-cache-external-linker`. |
| `--cuda-graph-backend-prefill breakable`, `--cuda-graph-max-bs-prefill N` | Replay prefill steps of up to N tokens per DP rank from breakable CUDA graphs; larger steps run eagerly. DeepSeek-V4 leaves these graphs off unless the backend is set, because the default capture list runs to the whole chunk. `examples/gb300/v41-flash.yaml` sets `breakable` and 8,192 on the prefill role: ~7.8 GB per GPU, captured after the KV pool is sized. It also sets that role's `--chunked-prefill-size` to 8,192 tokens per DP rank (32,768 for DP4), so every prefill step replays: under DP attention the ranks step together, and one rank's eager chunk would hold every other rank's prompts for its whole step. |
| `SGLANG_PREFILL_CHUNK_SHARE` | FCFS chunk sharing, as a share between 0 and 1. While a long prompt's chunked prefill runs on past a pass, the waiting prompts that fit whole beside it join that pass in arrival order. The ones that do not fit are skipped, keeping their place, and none is reordered. The chunk keeps at least this share of the pass's chunk budget (page-aligned). Both the chunk's cap and the admission scan look at most 32 waiting prompts per pass. The cap sizes the room from each prompt's prefix match; a waiting prompt not matched yet is matched once for it, so a short uncached part on a long cached prefix is not counted at its full length. 0 (default): plain FCFS, where every prompt behind a long prompt waits for all its chunks. `examples/gb300/v41-flash.yaml` sets 0.5 on the prefill role. At CC c=3072, 98% of the P-legs that queued 1 s or more did so behind another prompt's 8,192-token chunks. Shortest-prefill-first, which reorders the queue instead, starved the long prompts there and lost their cached prefixes while they waited. |
| `SGLANG_PREFILL_CHUNK_SHARE_ALLOWANCE` | With `SGLANG_PREFILL_CHUNK_SHARE`, how much other prompts may take of one chunked prompt's passes, as a multiple of its own uncached tokens (the prompt beyond its cached prefix when it starts chunking). The prompts that join its passes spend it by their tokens. The chunk's cap reserves at most what is left, and once it is spent the chunk takes whole passes again. A chunked prompt then completes at most this fraction of its own prefill work later than under plain FCFS, plus the same fraction of the chunked prompts ahead of it, whatever the arrivals. 0 (default): no cap. `examples/gb300/v41-flash.yaml` sets 0.1 on the prefill role: at CC c=3072, 0.25 cost prompts over 32K tokens up to 15% at TTFT p99, and 0.1 kept them within 5% for a similar gain in the overall TTFT p99. |

### Expert placement over several nodes

An MoE engine whose EP group spans several nodes (`--ep-size` over `--nnodes`) can keep one
node's expert placement on every node, so each node holds the same expert weights whether it
serves alone or in a larger group.

| Flag or variable | Description |
|---|---|
| `--ep-placement-scope node` | The placement (`--init-expert-location`, `--ep-num-redundant-experts`) describes one node's EP ranks and repeats on every node: the ranks at the same position on every node hold the same experts in the same rows. Default `group`: one placement over the whole EP group. |
| `--ep-dispatch-algorithm active` | Every rank dispatches a logical expert to the same active replica(s): one per expert plus extra replicas for the most loaded experts, so each GPU runs about (experts + EP size) / EP size of its resident experts, 17 of 96 for DeepSeek-V4.1-Flash over EP24. With `--enable-eplb` a rebalance chooses a new active set from the expert statistics without moving weights, so every engine of the placement keeps the same rows. The default under `--ep-placement-scope node`, on one node or several; needs that scope. |
| `--ep-redundant-experts-mode runtime` | With `--ep-placement-scope node`: every GPU holds its base rows (each expert once per node, the same in every engine and never moved), then `--ep-num-redundant-experts` / (EP ranks per node) redundant rows. Each redundant row holds a copy of an expert whose base row is on another GPU of the node. At startup the rows are planned from the `--init-expert-location` counts. On a one-node engine, every rebalance of `--enable-eplb` plans them again from the window's counts (DeepInfer's EPLB objective with the base pinned) and copies the changed rows from their base rows between the node's GPUs through a symmetric-memory mirror; all replicas are active. An engine over several nodes keeps its start rows and chooses its active replicas among base and redundant rows. Default `static`: the redundant experts are placed with the others at startup. |
| `--eplb-algorithm deepinfer_global` | DeepInfer's EPLB placement: replicas and ranks chosen against the per-step peak loads of the statistics window, not its summed load. |
| `SGLANG_EPLB_ACTIVE_EXTRA_REPLICAS` | Extra active replicas per rebalance. Default `-1`: one per EP rank. |
| `SGLANG_OPT_DEEPGEMM_MEGA_MOE_ACTIVE_SLOTS` | `1`: under `active`, the DeepGEMM Mega MoE kernel addresses each rank's active slots instead of its resident rows on any group (a measurement switch). Default off: only where the resident rows exceed the kernel's 2048 experts per group or 512 per rank, such as 96 rows per GPU over EP24, which the kernel sees as 24 x 17 = 408 experts. Each rank then keeps an active-slot store, copies of its active rows (13 GB per GPU for DeepSeek-V4.1-Flash at EP24), filled before the KV cache is sized and refreshed on its own GPU at each switch of the active set. The resident rows never move, and any of them can be active. When the kernel counts the experts' loads (the `stat` recorder), the DeepGEMM gate writes the slots' ids directly; otherwise one gather per MoE layer turns the routed physical ids into them. |

The DSpark draft MoE follows the same placement and dispatch. With `--enable-eplb` it is a
balancer group of its own, as in DeepSeek's reference engine: it records its own expert
statistics, and each rebalance also chooses the draft's active replicas, with as many extra
replicas as give every GPU the same number of active experts (40 over EP24, 7 per GPU). Under
`active` the shared expert runs inside the Mega MoE kernel
(`SGLANG_OPT_DEEPGEMM_MEGA_MOE_FUSE_SHARED_EXPERTS=1`, the default);
`--enforce-shared-experts-fusion` is refused with an active-slot store.

### DeepSeek-V4.1 Engram tables

DeepSeek-V4.1's Engram layers (1 and 14) look up 24 rows per token in two hash tables of 202 GB
together (fp8 rows, e8m0 scales). By default each worker shards them over its TP group in GPU
memory and gathers every DP rank's lookups with two collectives per layer, so the rows a GPU holds
depend on the worker: 51 GB on a 4-GPU worker, 8.5 GB in a 24-GPU one. The placements below
are stored per node instead: every node holds the whole table, whatever its worker spans, and a
rank reads its own tokens' rows with no collective.

| Variable | Description |
|---|---|
| `SGLANG_OPT_DSV41_ENGRAM_PEER_SHARDS=1` | Shard the tables over the node's GPUs in GPU memory (51 GB per GPU on a 4-GPU node); every GPU maps its node's shards and reads them over NVLink. Takes precedence over the host table. |
| `SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE=1` | Keep the tables in host memory, read by the GPUs in place (NVLink-C2C on Grace). `SGLANG_DSV41_ENGRAM_HOST_TABLE_LAYOUT=numa` shards them over the node's GPUs like the peer shards, each shard a CUDA allocation on its GPU's host NUMA node that every GPU of the node maps. `shared` (the default) keeps one copy per node in a shared memory file mapped by every rank on it (the ranks on a node share a PID namespace); its lookups are fast only with huge pages, which a shared memory file gets only when `/sys/kernel/mm/transparent_hugepage/shmem_enabled` allows them. Either is resident before the host KV tier is sized, so auto-sizing gives that tier the rest. `per_rank` keeps each rank's TP shard and gathers like the default. |
| `SGLANG_OPT_DSV41_ENGRAM_PREFETCH` | With these placements, a prefill step looks up every Engram layer's rows on a side stream as soon as the token hashes exist; each Engram layer waits only for its own rows, so the reads overlap the layers before it. Decode and verify steps, a few rows per rank, look up at the layer. Default `1`. |

### Environment

The engine keeps SGLang's `SGLANG_*` variables. Set these yourself:

| Variable | Description |
|---|---|
| `SGLANG_HOST_IP` | Address Mooncake and the KV events advertise. Set it when the default route is not reachable from the other workers. |
| `WITH_NVIDIA_PEERMEM=0` | Register GPU memory with RDMA through dma-buf. Set it on hosts without the `nvidia_peermem` module, such as GB300 nodes and gVisor sandboxes. |
| `SGLANG_V41_DECODE_TOKEN_BLACKLIST` | Comma-separated token ids that are never sampled: -inf on the target model's next-token logits before sampling and speculative verify, as DeepSeek's reference engine masks them. `1` masks DeepSeek-V4.1's EOS, so a trace replay runs every output to its recorded length. Empty (default): off. |
| `SGLANG_V41_EPLB_EARLY_FIRST_REBALANCE` | `1`: the first EPLB rebalance after `--eplb-rebalance-num-iterations` / 4 forward passes (at least the statistics window), as DeepSeek's reference engine does; later ones keep the full interval. Default off. |
| `SGLANG_EXPERT_BALANCEDNESS_REPORT_INTERVAL` | Forward passes per report of `--expert-balancedness-report-mode`: each rank keeps its per-pass GPU loads and reduces them to rank 0 once per report, which then logs or exports the balancedness of every pass in it (the Prometheus summary labels them with the forward mode of the pass that completes the report). Default `128`, as DeepSeek's reference engine gathers its load statistics; `1` reports every pass. Under `--moe-a2a-backend megamoe` the expert counts of a layer routed by the DeepGEMM gate come from the Mega MoE kernel, which adds the tokens each local expert receives. |
| `SGLANG_OPT_DSV41_BLOCKWISE_REJECTION` | `1`: a sampled DSpark verify step accepts with block-wise rejection: per-row logit statistics and counter-based draws instead of full-vocabulary probability tensors, the same distribution of output tokens. A top-k that every request has, no wider than 4,096, keeps each target row's logits at or above its k-th largest (ties with it kept, as the sampler's top-k); steps with top-p, a wider top-k or a request without one next to one with it keep the classic accept. Default off; on in `examples/gb300/v41-flash.yaml`. |
| `SGLANG_OPT_DSV41_DSPARK_MHC_FUSIONS` | `1`: the DSpark draft's stages (CUDA) fuse each hyper-connection seam between their sub-layers into one mega mHC launch, as the target's layers do (and as DeepInfer's draft does): a sub-layer's post, the next one's pre and its norm, within a stage and across stages. The draft's input and its final collapse stay as they are. `0` runs each seam as separate post, pre and norm kernels. Default off; on in `examples/gb300/v41-flash.yaml`. |
| `SGLANG_OPT_DSV41_MERGE_INDEX_Q` | `1`: in a DeepSeek-V4.1 layer with a local indexer, the attention's `wq_b` also holds the indexer's query projection (rows appended at load, as DeepInfer's `q_b_proj`), so one GEMM over `q_lora` makes both queries and the indexer reads its columns of the output in place. CUDA MegaAttention layers without attention TP or CP decode attention TP only; others keep two GEMMs. Default off; on in `examples/gb300/v41-flash.yaml`. |
| `SGLANG_OPT_DSV41_MERGE_INDEX_WEIGHTS` | `1`: in a DeepSeek-V4.1 kv_source layer, which owns a compressor and an indexer, the compressor's projection (`wkv_gate`, or `wkv` at ratio 1) also holds the indexer's `weights_proj` rows (appended after load, as DeepInfer's `current_hidden_proj`). In decode and verify one GEMM over the hidden state makes both; the fused write kernels and the index-query kernel read their columns of the output in place, and the head weights round to bf16 as `weights_proj`'s own output. CUDA with the fused ratio-1/2 kernels only; prefill and other layers keep their own GEMMs. Default off; on in `examples/gb300/v41-flash.yaml`. |
| `SGLANG_OPT_DSV41_WQ_B_DEEPGEMM` | `1`: a DeepSeek-V4.1 MegaAttention layer on Blackwell whose `wq_b` runs FlashInfer's MXFP8 GEMM also keeps DeepGEMM-packed weight scales. At the row counts where DeepGEMM's MXFP8 GEMM is faster for that `wq_b` in the served decode engine (a table per output width from kernel profiles, `deepseek_v4.wq_b_deepgemm_rows`), the q-norm writes DeepGEMM's packed UE8M0 scales instead of FlashInfer's 128x4 ones and `wq_b` runs on DeepGEMM, as DeepInfer's does; every other row count, prefill included, keeps FlashInfer. DeepGEMM's output equals FlashInfer's default tactic's bit for bit. Default off; on in `examples/gb300/v41-flash.yaml`. |
| `SGLANG_SYMMETRIC_PUBLISH_ASYNC_READBACK` | `1`: a symmetric owner reads an exported chunk's page ids and generations, and the generations its lease checks at CHUNK_READY and FINAL, with copy-engine copies after the scheduler loop's last pre-WAR mark, so the scheduler thread does not wait for the forward it has just launched. Covers the plain paged allocator and DeepSeek-V4's hybrid pools; other pool shapes keep the blocking read. `SGLANG_SYMMETRIC_PUBLISH_ASYNC_READBACK_CHECK=1` also runs the blocking read and logs any difference as `check mismatch`. Needs the overlap scheduler loop. Default off; on for the prefill role in `examples/gb300/v41-flash.yaml`. |
| `SGLANG_DP_SYNC_AHEAD` | `1`: under DP attention, the overlap loop gathers each decode pass's DP sync rows one pass ahead. When a rank forms a pass, it sends its next pass's row (the requests that continue plus the imports that landed) by an asynchronous all-gather on a gloo group; the next decode pass takes the gathered rows instead of syncing the ranks before its launch, so no rank's launch waits for another rank's host work. A rank merges no more requests than its row, and a pass whose rows show prefill work, an extend batch or a health check on any rank syncs as before. Off, with a warning, under attention TP or CP, two-batch overlap, the elastic WORLD gather, DP spec prefill coordination or a sync on the device group. Default off; on for the decode role in `examples/gb300/v41-flash.yaml`. |
| `SGLANG_SYMMETRIC_IMPORT_HEADROOM_TOKENS`, `SGLANG_SYMMETRIC_IMPORT_HEADROOM_SWA_TOKENS` | Tokens a symmetric reader keeps free in its FULL pool and, with the SWA-tail import, in its SWA pool, ahead of its imports. In each pass in which the rank admitted and merged no import, it evicts radix-cache leaves (LRU, through the tree's own eviction) toward these targets for at most `SGLANG_SYMMETRIC_IMPORT_HEADROOM_BUDGET_MS` (default `0.5`; at least one leaf a pass), so an import's own admission pass seldom evicts. Admission still counts free plus evictable pages. Default `0` (off); `1048576` and `32768` for the decode role in `examples/gb300/v41-flash.yaml`. |
| `SGLANG_SYMMETRIC_IMPORT_ADMITS_PER_PASS` | At most this many imports a symmetric reader admits (allocates) in one scheduler pass, at request arrival and in the pass's admission walk together; the rest wait at the head of the queue, in order, for the next pass. Without late decode only. Default `0` (no cap); `1` for the decode role in `examples/gb300/v41-flash.yaml`. |
| `SGLANG_HICACHE_WRITE_PACE_BYTES`, `SGLANG_HICACHE_WRITE_PACE_BACKLOG_BYTES` | With the deferred write submit (`SGLANG_PREFILL_DEFER_WRITE_SUBMIT`, or `SGLANG_PREFILL_UNSERIALIZE_LOOP`, which the symmetric preset sets for overlap loops), each flush (right after a launch) submits at most this many bytes of HiCache write-through copies. Each merged write is cut into page-aligned slices, submitted in order over the following flushes, and acked once, after its last slice. Its nodes stay write-pending until then. Slices are cut for the DeepSeek-V4 paged host pools; other pools go whole. Above `SGLANG_HICACHE_WRITE_PACE_BACKLOG_BYTES` of unsent slices (default `0`: 16 times the per-flush bytes) a flush submits them all. A blocking write-back submits them all. Default `0` (off: each flush submits its writes whole); `33554432` for the prefill role (with SM copy) and `0` for the decode role (with staged batch Copy-Engine DMA) in `examples/gb300/v41-flash.yaml`. |
| `SGLANG_HICACHE_HOST_HEADROOM_TOKENS`, `SGLANG_HICACHE_HOST_HEADROOM_TOKENS_PER_PASS` | With the deferred write submit, each flush (right after a launch) evicts host-tier LRU nodes until this many tokens of the anchor host pool are free, at most `SGLANG_HICACHE_HOST_HEADROOM_TOKENS_PER_PASS` (default `65536`) a flush. A finished request's backup then seldom evicts the host tier inside its insert. Host pools with a shared allocation domain are left alone, and the queued-prefix guard's locks are kept. Default `0` (off); `1048576` for the decode role in `examples/gb300/v41-flash.yaml`. |
| `SGLANG_FINISH_RELEASE_TOKENS_PER_PASS` | With the deferred write submit, a finished decode request's KV release (the tree checkpoint of its prompt with its KV events and write-through backup, then the frees) waits for the loop's next flush, right after the next launch, instead of running in result processing between the forward's wait and that launch. Each flush releases the oldest waiting requests, at most this many prompt tokens of them and at least one request. A backlog above 16 times this is released at once. Their writes go out with the flush after. Until then a request keeps its pages, tree locks and request row, and the scheduler is not idle. Not for mamba trees, HiSparse, MLX overlap, KV session retention, or requests in a session. Default `0` (off); `131072` for the decode role in `examples/gb300/v41-flash.yaml`. |
| `SGLANG_OPT_DSV41_TARGET_VERIFY_METADATA_GLUE`, `SGLANG_OPT_SKIP_GLUED_REPLAY_VIEW`, `SGLANG_OPT_DSV41_DSPARK_PREPARE_INPUTS_ONCE`, `SGLANG_OPT_DSV41_DSPARK_MID_FOLD`, `SGLANG_OPT_DSV41_DSPARK_SKIP_PREFILLED_INPUTS` | `1` each: less eager host-launched work between a DSpark decode step's draft and target-verify graphs. The target verify runner replays its attention-metadata prep as a captured glue graph, one per graph key, where the attention backend declares that prep host-free. A decode or verify replay whose glue graph is captured skips building the replay `ForwardBatch` view, since its graphs read slots and buffers by address. One launch builds the verify window and puts the bonus token in the draft anchor column, in place of two adds, `assign_extend_cache_locs` and a copy. The draft graph's tail writes the verify ids (`[anchor \| draft tokens]`) into the sampler's buffer, so the step skips its eager concat. A pre-planned verify replay skips copying again the `input_ids` and positions its plan already loaded. Default off; on for the decode role in `examples/gb300/v41-flash.yaml`. |
| `SGLANG_OPT_DROP_MEGA_MHC_BARRIER_MEMSETS` | `1`: a full CUDA graph (one graph per shape, as decode captures) is captured with `keep_graph`, and before it is instantiated loses the memset nodes that zero DeepGEMM mega mHC's split barriers. The image's DeepGEMM launcher issues one before every `mega_mhc` (2 rows at a 2 MiB pitch); the kernel stores its own per-launch epoch in those barriers before waiting on them, and DeepInfer's DeepGEMM zeroes them once per stream only. A memset is dropped only if its dependents are all mega mHC kernels, which then depend on its dependencies. Default off; on for the decode role in `examples/gb300/v41-flash.yaml`. |
| `SGLANG_FLUSH_SLACK_MAX_HOLD` | `> 0`, in the overlap loop with attention TP 1: after a launch, the flush runs its optional work only while the forward the loop processes next is still running, i.e. while the rank is ahead of its GPU. That work is the finish releases, the host-tier top-up, and the pacing pump below its backlog bound. A rank behind its GPU skips it. A finished request waits at most this many such flushes. Default `0` (off); `8` for the decode role in `examples/gb300/v41-flash.yaml`. |
| `SGLANG_POST_LAUNCH_BUDGET_MS` | `> 0`, with `SGLANG_FLUSH_SLACK_MAX_HOLD`: a time budget per pass for the deferrable work after a launch. That work is the import walk after the launch (`SGLANG_SYMMETRIC_ADMIT_AFTER_LAUNCH`), the pacing pump, the host-tier top-up and the finish releases (`srt/managers/scheduler_components/post_launch_budget.py`). While the forward the loop processes next still runs, an item starts if the time since the launch, plus a running estimate of its own duration, fits in the budget. An item larger than what is left still starts while at most half of the budget is used, and then runs nearly alone. The walk admits past `SGLANG_SYMMETRIC_IMPORT_ADMITS_PER_PASS` only within it. An item the budget refuses waits as with `SGLANG_FLUSH_SLACK_MAX_HOLD`. An import waits at most that many passes, then is admitted one a pass. Passes without a launch run everything. Default `0` (off); `3` for the decode role in `examples/gb300/v41-flash.yaml`. |
| `SGLANG_SYMMETRIC_ADMIT_AFTER_LAUNCH` | `1`: a symmetric worker's import admission (the D-leg's page allocation and the start of its pull) runs once per pass, right after the launch, instead of at the request's arrival and in the pass's pre-schedule before it (`srt/disaggregation/symmetric/admit_after_launch.py`). It needs late decode (`alloc` or `choose`) or a worker that never prefills a P-leg (`--disable-peer-kv`, a static split's decode worker), and `SGLANG_HICACHE_DECODE_CLEAR_CONSUMER=1`. Turned on with late decode choice; on, with `SGLANG_HICACHE_DECODE_CLEAR_CONSUMER`, for the decode role in `examples/gb300/v41-flash.yaml`. |
| `SGLANG_KV_EVENTS_WIRE_FORMAT` | Encoding of the published KV events. `ei_array` (default): positional msgpack arrays, the format the router's KV directory (`sgl-kv-indexer`) decodes, and replay replies framed `[empty, sequence, payload]` as the router's KV-event bridge reads them. `upstream_map`: SGLang's tagged maps and its replay framing with the topic frame, for consumers that expect upstream SGLang's format. |
| `SGLANG_DISAGGREGATION_TRANSFER_STALL_TIMEOUT` | `--disaggregation-mode prefill` and `decode`: seconds a KV transfer that has started may go without progress before its request fails on both sides, which frees its KV on both (default 300; 0 turns it off). The prefill counts from the request's last queued chunk and restarts at each chunk the transfer engine completes. A Mooncake prefill reports each completed chunk to the decode, which restarts its count at each report and at the prefill's Success, and fails a request whose metadata has not arrived this long after the Success. A prefill that keeps sending chunks stays open however long it runs; before the first chunk the decode applies `SGLANG_DISAGGREGATION_WAITING_TIMEOUT`. |
| `SGLANG_FAILED_SESSION_CONSECUTIVE_FAILURES` | Mooncake prefill: a failed send fails only its own request. The decode session is marked failed, which fails every later transfer to it at once until a probe reaches it, after this many consecutive failed sends (default 3; a successful send restarts the count), or when the probe that follows a failed send fails. The probe runs every `SGLANG_FAILED_SESSION_PROBE_INTERVAL_S` seconds (default 30). 1 marks the session failed at its first failed send. |

The features turn on the variables they use, and the engine logs them in one
`Symmetric defaults:` line. Set a variable to `0` to keep it off.

| When | Variables turned on |
|---|---|
| Late decode (`alloc` or `choose`) | `SGLANG_SYMMETRIC_PD_IMPORT_LOCAL_RESERVE=1`, `SGLANG_SYMMETRIC_PD_IMPORT_BUDGET_FRACTION=1.0` |
| Symmetric mode | `SGLANG_PREBUILT_NONBLOCKING_H2D`, `SGLANG_PREFILL_UNSERIALIZE_LOOP`, `SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT=1500`, `SGLANG_DISAGGREGATION_WAITING_TIMEOUT=1500`, `SGLANG_RETRACT_BACKUP_MAX_GB=20`; with the peer KV servicer `SGLANG_PEER_KV_PUSH_FAST`; with the host tier on plain TP `SGLANG_HICACHE_PIPELINED_SYNC` and `SGLANG_HICACHE_SKIP_IDLE_SYNC`; with `--kv-events-config` `SGLANG_KV_EVENTS_LAZY_LOAD_BACK`, `SGLANG_KV_EVENTS_LAZY_FAST_BUILD`, `SGLANG_KV_EVENTS_BATCH_PUBLISH` |
| Late decode choice | `SGLANG_SYMMETRIC_IMPORT_L2_RESTORE`, `SGLANG_SYMMETRIC_SKIP_REUSED_PREFIX_PUBLICATION`, `SGLANG_SYMMETRIC_PUBLISH_AFTER_RESULT`, `SGLANG_SYMMETRIC_BUDGET_STANDARD_PD`, `SGLANG_SYMMETRIC_LAUNCH_THREAD`, `SGLANG_SYMMETRIC_ADMIT_AFTER_LAUNCH`, `SGLANG_HICACHE_DECODE_CLEAR_CONSUMER`, `SGLANG_DECODE_SELECTION_METRICS`; with retention also `SGLANG_KV_SESSION_ADMIT_TAG` |
| Prefill work snapshot | `SGLANG_PREFILL_ROUTING_SNAPSHOT`, `SGLANG_SYMMETRIC_ROUTING_SNAPSHOT`, `SGLANG_PREFILL_ROUTING_SNAPSHOT_MAX_RECORDS=256`, `SGLANG_PREFILL_ROUTING_SNAPSHOT_MAX_BYTES=98304`, `SGLANG_LOAD_SNAPSHOT_SLOT_BYTES=131072` |
| DSA or MLA host dedup | `SGLANG_DSA_HOST_DEDUP_FANOUT=ce_peer` or `SGLANG_MLA_HOST_DEDUP_FANOUT=ce_peer` with `--hicache-io-backend direct --hicache-mem-layout page_first_direct`; on GB300 also `SGLANG_DSA_HOST_DEDUP_LAYER_PARTS=8`, `SGLANG_DSA_HOST_DEDUP_PART_PLAN=hybrid`, `SGLANG_DSA_HOST_DEDUP_STREAM_REDRAW=1`; with DSA dedup `SGLANG_DSA_HOST_DEDUP_SHARED_VERIFY=0`. Set the fan-out variable to `nccl` for the NCCL broadcast with `--hicache-io-backend kernel --hicache-mem-layout page_first`. |

A variable turned on this way that the model or the scheduler loop does not support, such as
the L2 restore on DeepSeek-V4, is turned off again with a log line.

## Router (`sgl-router`)

### Required

| Flag | Description |
|---|---|
| `--model-id NAME` | The served model name. The router serves one model. |
| `--tokenizer-path PATH` | Local `tokenizer.json` or a Hugging Face repo id. |
| `--policy symmetric_pd` | Pick a P and a D for every request over symmetric workers. |
| `--symmetric-pd-worker URL,BOOTSTRAP_PORT,P_WEIGHT,D_WEIGHT` | One per worker. The weights set the starting role: `1,0` prefill, `0,1` decode; `0` excludes the worker from that leg. |
| `--kv-indexer-url URL` | The KV directory's query URL (`query_url` in the indexer's `ready.json`). |
| `--kv-worker-map JSON` | Maps indexer instance IDs to workers and their peer KV servicers: `[{"id": 20001, "url": "...", "servicer": "host:18100"}]`. A DP-attention worker has one entry per DP rank with its `"dp_rank"` and that rank's servicer; the router then places, prices and pulls per (worker, DP rank) and sends the chosen rank with the P leg as `routed_dp_rank`. An entry without a servicer is never a pull source. |
| `EVOLVING_INFRA_PREPARED_CONFIG=FILE` | Prepared-path contracts (environment variable). See [Prepared path](#prepared-path-config). |

### On by default with `--policy symmetric_pd`

`--symmetric-pd-preset paper` (the default) sets these when the flags leave them unset. A flag
that is given wins.

| Feature | Flags it sets |
|---|---|
| Prefill placement by predicted time to first token, with peer pulls | `--symmetric-pd-p-select cost-function`, `--symmetric-pd-pull-hint`, `--symmetric-pd-pull-from-any-holder`, `--kv-pull-hint-min-incremental-tokens 512`, `--prefill-poll-ms 100`. On when `--kv-indexer-url` is set and `--kv-worker-map` names the servicers; otherwise `cache-first` |
| Prefill completion forecast and global queue (with the cost function) | `--prefill-wait forecast`, `--global-queue`, `--global-queue-room forecast`, `--forecast-next-pass-lag`, `--move-margin 0`, `--max-state-age-ms 5000`, and the error table built into the router. The paper's runs used `--prefill-wait tokens --global-queue=false`; the GLM-5.2 and DeepSeek-V4-Flash configs pin these |
| Late decode choice | `--pd-late-decode choose --pd-late-decode-rule fit_req --pd-late-decode-candidates all --pd-late-decode-local off --pd-late-decode-fit-native --pd-native-decode-state` |
| KV session retention | `--symmetric-pd-kv-session-retention`; `--symmetric-pd-no-kv-session-retention` keeps it off for a model whose engine runs without it (a Mamba state, or sliding-window layers outside DeepSeek-V4) |
| Placement basics | `--symmetric-pd-force-split`, `--symmetric-pd-d-select round-robin`, `--symmetric-pd-load-poll-ms 100`, `--symmetric-pd-import-cache-policy retain` (a D may become a P later, so imported KV follows the host write policy), `--kv-indexer-timeout-ms 200` and `--kv-indexer-timeout-ms-per-100k-tokens 40` (the KV directory's lookup of a token-id prompt gets 200 ms plus 40 ms per 100,000 tokens, its hashing time at load), `--symmetric-pd-affinity-bound holder` (cache-first never moves a cached prompt off its holder) |

### Tuning

| Flag | Description |
|---|---|
| `--copy-price X\|auto` | Price per fetched token of the second copy a KV fetch creates (default 4.6). `auto` measures it while serving: from the conversations in flight when requests carry an agent identity (`x-kv-session-context` or `x-agent-context`), otherwise from the requests in flight on each P. `--copy-price-min`, `-max` and `-fallback` bound it and give the value before the first measurement; the router warns once when it stays on the fallback, and the placement trace records the price of every decision. |
| `--prefill-rate-tokens-per-s R\|auto` | Prefill tokens one P computes per second, which turns wait and fetch time into tokens (default 13500). `auto` measures it. |
| `--fetch-fixed-ms N`, `--fetch-ms-per-100k-tokens N` | Time of one KV fetch: a fixed part (default 450 ms) and a part per 100k fetched tokens (default 100 ms). |
| `--prefill-wait tokens\|forecast` | Where a P's wait comes from. `tokens`: the router's count of uncached tokens routed to it. `forecast` (the preset's default): the prefill completion forecast from the engine's reported state, which also fits a model whose prefill time is not proportional to tokens (images). A P that cannot have a forecast (chunk or page size outside the error table, no routing snapshot) is placed exactly as with `tokens`, with a warning naming the reason. |
| `--forecast-error-table FILE` | The forecast's error bounds (schema `forecast-error-table.v2`). Default: the table built into the router, fitted for engines with 8192-token chunks and 64-token pages; a P with another chunk or page size has no forecast. |
| `--forecast-fit FILE`, `--forecast-push-port PORT`, `--forecast-next-pass-lag[=false]`, `--max-state-age-ms N`, `--move-margin M` | Forecast settings: offline step-model constants in place of the online fits (needed for a P that is never idle), the port of the engines' state push (engine `SGLANG_PREFILL_STATE_PUSH_PORT`), the lag of a request's next pass, the oldest engine state the forecast uses (default 1500 ms; 5000 with the preset), and how far a gain must exceed the forecast's error bound before a request leaves the worker that holds its cache (default 1; 0 with the preset). |
| `--global-queue[=false]`, `--global-queue-room tokens\|forecast` | Hold a request that no P is bound to in one router queue until its cheapest P has room, by queued tokens or also by the forecast drain time. On with the preset. |
| `--prefill-poll-ms N` | How often the router reads each P's prefill progress (default 100). |
| `--placement-trace FILE` | Write every placement decision to a new JSONL file (schema `placement-trace.v1`). |
| `--symmetric-pd-p-select cache-first\|cost-function` | `cache-first`: the worker with the best cache hit unless it is overloaded. `cost-function`: the lowest predicted wait plus compute plus pull cost. See [Placement](placement.md). |
| `--symmetric-pd-affinity-bound requests\|work\|holder` | When `cache-first` lets a cached prompt leave the worker that holds it. `holder` (the preset's): never. `work`: only for a worker whose queued uncached tokens are at most the prompt's uncached tokens there and that finishes the prompt before the holder's queue reaches it. `requests` (without the preset): whenever the in-flight prefill counts are imbalanced beyond `--symmetric-pd-balance-abs-reqs` and `--symmetric-pd-balance-rel`. |
| `--pd-late-decode-rule fit_req\|d1` | How late decode choice picks D. Late decode choice applies to `/v1/completions` and `/v1/chat/completions`; a native `/generate` request gets its D at arrival. A chat request with `n` above 1 is refused, as a batch prompt is. |
| `--chat-tools-tokenize` | A chat request with `tools` is placed on token ids from an engine's `/v1/tokenize` (prompt length, KV directory query, pull hint). The router's chat encoder renders messages only, so without the flag such a request matches no cached prefix. The ids are not forwarded to the engine; a tokenize that fails or takes over 3 s leaves the request placed as without the flag. Off by default; the configs in `examples/agents` turn it on. |

### Reproduction flags

These flags are hidden from `--help`. They reproduce or compare runs and are not needed to serve.

| Flag | Description |
|---|---|
| `--symmetric-pd-decision-replay FILE`, `--symmetric-pd-decision-replay-header NAME` | Replay the per-request (P, D) choices of a reference run, keyed by the routing-key header. |
| `--pd-decision-replay FILE`, `--pd-decision-replay-header NAME` | The same for the traditional P/D path (not `--policy symmetric_pd`). |
| `--symmetric-pd-trace-session-moves` | Add a `session_move` record to the placement trace for each request with a session identity. |
| `--symmetric-pd-w-hit`, `--symmetric-pd-w-backlog`, `--symmetric-pd-w-role`, `--symmetric-pd-w-xfer`, `--symmetric-pd-w-dload` | Weights of `--symmetric-pd-p-select score`. |
| `--gateway-ca-cache-threshold`, `--gateway-ca-balance-abs-threshold`, `--gateway-ca-balance-rel-threshold`, `--gateway-ca-eviction-interval-secs`, `--gateway-ca-max-tree-size` | The sgl-model-gateway cache-aware baseline (`--policy gateway_cache_aware` or `--symmetric-pd-p-select gateway-cache-aware`). |
| `--pd-late-decode-local off` | Accepted for command lines of sgl-model-gateway; only `off` is supported. |

### Dynamic P/D

| Flag | Description |
|---|---|
| `--symmetric-pd-external-role-control` | Accept role changes on `PUT /symmetric_pd/roles`. Needed by the [planner](dynamic-pd.md). |
| `EVOLVING_INFRA_ROLE_CONTROL_TOKEN_FILE=FILE` | Token the role API requires (environment variable; at least 32 characters). |
| `--symmetric-pd-role-drain-timeout-secs N` | How long a worker moving from decode to prefill waits for its decode legs before moving them elsewhere (default 5). |

### Timeouts

| Flag | Description |
|---|---|
| `--request-timeout-secs`, `--stale-request-timeout-secs` | Agent requests with long contexts can run for many minutes. The benchmarks use 3600. |

<a id="prepared-path-config"></a>

## Prepared path

The frontend and the router share one contract per model configuration: page size, EAGLE or not,
model path and cache namespace must match on both sides and match the engines.

Router (`EVOLVING_INFRA_PREPARED_CONFIG`):

```json
{"callback_url": "http://router:30900/symmetric_pd/events", "max_inflight": 4096,
 "contracts": {"dsv4": {"page_size": 256, "is_eagle": false, "model_path": "/models/dsv4", "cache_namespace": null}}}
```

| Key | Description |
|---|---|
| `max_inflight` | Prepared executions the router holds at once; a plan beyond it is refused. |
| `decode_unresolved_expire_secs` | A decode leg reported failed or cancelled without the engine's confirmation ends after this long without a callback (default 300; 0 = never). |
| `silent_expire_secs` | A claimed execution without any callback for this long is treated as abandoned by its frontend: its decode leg ends, and its prefill reservation leaves once the prefill worker no longer lists the request (default 7500; 0 = never). Keep it above the frontend's `request_timeout_seconds`. |

Frontend (`python -m evolving_infra.router.frontend --config FILE`):

| Key | Description |
|---|---|
| `config_id` | The contract name in the router config. |
| `model_path`, `page_size`, `is_eagle`, `cache_salt` | Must match the contract (`cache_salt` matches `cache_namespace`). |
| `tokenize_endpoint` | An engine's `/tokenize`. |
| `targets` | Every engine `/generate` URL the frontend may send to, mapped to the `config_id`. |
| `hash_mode` | `dynamo`: hash pages the way the KV directory does. |
| `callback_targets` | Must contain the router's `callback_url`. |
| `context_length`, `max_staging_bytes`, `ttl_seconds` | Input size limit, memory for staged inputs, and how long an unused prepared input is kept. |
| `request_timeout_seconds` | Limit on one request including its whole streamed output (default 7200). |

Run one frontend per client process.

## KV directory (`evolving_infra.router.indexer`)

One JSON file: `model_name`, `block_size` (the engine page size), `eagle`, the indexer and query
ports, and one entry per worker with its `instance_id` (the `id` in `--kv-worker-map`) and the
engine's KV event endpoints. The [quickstart](quickstart.md#2-start-the-kv-directory) has a
complete example.

## Planner

See [Dynamic P/D](dynamic-pd.md#configuration).

## Launcher config

`evolving-infra serve --config <file>` reads one YAML file ([`examples/`](../examples/README.md)).
The launcher detects GPUs and RDMA NICs, lays out the ports and passes the presets; the file
holds what it cannot detect.

| Key | Meaning | Default |
|---|---|---|
| `model` | model directory, the same path on every host; holds `tokenizer.json` | required |
| `served_model_name` | the model name clients send | the directory's name, lower case |
| `page_size` | KV block size of engine, router and KV directory | 64 |
| `context_length` | maximum prompt length | 1048576 for the frontend |
| `gpus_per_worker` | TP size of one worker | all GPUs of a host; half of them on a single host |
| `dp_attention` | every GPU of a worker is one DP-attention rank (`--dp-size` = the worker's GPUs, `--enable-dp-attention`); each rank publishes its KV events to its own KV-directory instance | `false` |
| `prefill_workers` | workers that start as prefill | half of the workers |
| `roles` | `prefill` and `decode`, each with `engine_args` and `engine_env` added to the workers that start in that role (an option replaces the shared one of the same name), and `hosts_per_worker`; for a fixed P/D split only, so not with `--planner` | none |
| `roles.<role>.hosts_per_worker` | each worker of that role is one engine over this many hosts and all their GPUs (`--nnodes`, `--node-rank`, `--dist-init-addr` at its first host's HTTP port + 233). Needs `dp_attention`; such a worker starts on a host of its own, so the workers before it fill whole hosts. A prefill rank reaches its decode rank on the decode worker's first host, so a prefill worker may not have more DP ranks than a decode worker has there: in practice only decode workers span hosts. The first host's frontend serves every rank, so the launcher gives the engine two tokenizer workers and one detokenizer worker per host (`--tokenizer-worker-num`, `--detokenizer-worker-num`) unless the role's `engine_args` set them. A request's outputs all go to the detokenizer its rid hashes to, so every tokenizer worker's requests spread over all detokenizers | 1 |
| `roles.<role>.remote_frontends` | `{hosts: [...], workers: K, port: P}` for the role's one worker over several hosts: K more tokenizer workers on each listed host (by index; not the worker's own hosts), serving on port P there (`python -m decoupled_engine.launch_remote_frontend`). The tokenizer workers carry most of the frontend's CPU (~90 ms per real-trace request: the prompt, and every streamed step) and memory, and on the first host they share it with ranks every expert-parallel step waits for. The router sends the worker's requests to its remote frontends in turn (`--symmetric-pd-d-select round-robin` unless `router_args` choose); the first host keeps the DP controller, the detokenizers and its own `--tokenizer-worker-num` workers, which then only answer health checks (2 is enough). Remote workers reach the first host's router over TCP (`SGLANG_REMOTE_FRONTENDS`, at `--dist-init-addr` + 7) and take their outputs on a TCP socket of their own host | none |
| `retention` | KV session retention in the router; `false` for a model whose engine runs without it (a Mamba state, or sliding-window layers outside DeepSeek-V4) | `true` |
| `tokenizer` | the `tokenizers` file the router reads | `<model>/tokenizer.json` |
| `engine_env` | environment variables of every engine | none |
| `frontend` | settings added to the tokenizer frontend's config: `image_config` for image input, body and staging limits | none |
| `gateway` | start the agent gateway for coding-agent harnesses on port 30800 (`evolving_infra/router/gateway`); `host` is its bind address | off; `host` 127.0.0.1 |
| `engine_args`, `router_args` | flags appended to every engine and to the router | `--trust-remote-code`; none |
| `planner` | planner arguments ([Dynamic P/D](dynamic-pd.md)); used with `--planner` | none |
| `base` | another config file to start from; `engine_args` and `router_args` replace the base's options of the same name, including their values | none |

Both argument lists accept `--name=value` and separate tokens such as
`[--page-size, '64']`. A child option replaces the base option together with all
of its value tokens. Other options and their values keep their order. A value
in either form that names a file relative to the current directory is passed as
that file's full path, because the processes run in the work directory.

`examples/slurm/submit.py` also reads `benchmarks` (a map of name to replay: `workload`,
`concurrency`, `duration`, `warmup`, `prefill_workers`; `processes` and `shards` for several
client processes; `router_args`, `engine_args` and `planner` added to the served config for
that benchmark) and `slurm` (site settings).

When the stack is ready the first host writes `READY` and `stack.json` (router and tokenizer
URLs, model, block size, GPU and worker counts) to its work directory;
`benchmarks/replay/run_trie.py stack=<work dir>` reads it.
