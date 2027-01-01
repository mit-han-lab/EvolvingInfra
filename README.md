<p align="center">
  <img src="docs/assets/logo.png" width="120" alt="Evolving Infra logo">
</p>

<h1 align="center">Evolving Infra: Agent-Adaptive LLM Serving at Scale</h1>

<p align="center">
  <img src="docs/assets/affiliations.svg" width="860" alt="Georgia Institute of Technology, University of Illinois Urbana-Champaign, University of California, Berkeley, NVIDIA, OpenAI, Massachusetts Institute of Technology">
  <br><sub>Corresponding author: <a href="mailto:hao.kang.sys@gmail.com">hao.kang.sys@gmail.com</a></sub>
</p>

<p align="center">
| <a href="https://inference-rsi.com/"><b>Website</b></a> | <a href="https://arxiv.org/abs/2611.12304"><b>Paper</b></a> | <a href="https://deepwiki.com/mit-han-lab/EvolvingInfra"><b>Wiki</b></a> |
</p>

<p align="center">
  <a href="AGENTS.md"><img src="https://img.shields.io/badge/Agent--native-AGENTS.md-0F766E.svg" alt="Agent-native repository"></a>
  <a href="https://inference-rsi.com/"><img src="https://img.shields.io/badge/Website-inference--rsi.com-2A78D6.svg" alt="Website"></a>
  <a href="https://arxiv.org/abs/2611.12304"><img src="https://img.shields.io/badge/arXiv-2611.12304-b31b1b.svg" alt="Paper on arXiv"></a>
  <a href="docs/README.md"><img src="https://img.shields.io/badge/Docs-evolving--infra-6f42c1.svg" alt="Documentation"></a>
  <a href="https://deepwiki.com/mit-han-lab/EvolvingInfra"><img src="https://img.shields.io/badge/Wiki-DeepWiki-1F6FEB.svg" alt="Wiki on DeepWiki"></a>
  <a href="https://huggingface.co/datasets/crmsndu/evolving-infra-traces"><img src="https://img.shields.io/badge/Traces-Hugging_Face-FFD21E.svg?logo=huggingface&logoColor=FFD21E" alt="Agent traces on Hugging Face"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-green.svg" alt="License"></a>
</p>

> [!IMPORTANT]
> **Kimi K3.1 Pro on 48 GB300 GPUs.** With 400 concurrent coding agents, Evolving Infra and FlashStates delivered **2.74× the SLO token goodput** and **1.50× the total throughput** versus SGLang + Dynamo over 55 minutes of AgentX replay. Both systems used a simulated acceptance length of 4.05. The video compares all six configurations over 47.6 min (2.69× SLO token goodput).
>
> [Measurements and latency tradeoffs](docs/kimi-k31-pro-gb300.md) · [Deploy with natural DFlash2](skills/launch-kimi-k31-pro-gb300/SKILL.md)

https://github.com/user-attachments/assets/2e64bcb3-4204-4a76-b0e8-147630858e33

> [!IMPORTANT]
> **DeepSeek-V4.1-Flash on 48×GB300 NVL72:** On real Claude Code agent traces (`c=7040`, same-rack verified, 0 errors), Evolving Infra outperforms disk-backed **DeepInfer** (`48×Gen5 NVMe SSD`) by **3.10× Strict SLO Goodput** (`8,921` vs `2,875 tok/s/GPU` at `TTFT ≤ 5s, TPOT ≤ 40ms`), **5.67× faster TTFT** (`0.97s` vs `5.48s`, `-82.4%`), **-31.0% mean E2E latency** (`7.65s` vs `11.08s`), and **+17.3%–18.4% peak output throughput** (`9,670–9,764` vs `8,247 tok/s/GPU`), powered by Unified Shared L2 (`5.5 TB` GPUDirect RDMA), Symmetric Dynamic P:D (`7P:5D`/`5P:7D`, zero weight movement), and SpecPilot (`γ=6`). Follow the [`launch-dsv41-flash-gb300`](skills/launch-dsv41-flash-gb300/SKILL.md) skill to deploy it on your GB300 NVL72 cluster.



https://github.com/user-attachments/assets/0692dc32-8660-48a8-8672-7bc081489d4a



> [!TIP]
> **This is an agent-native repository.** Use your coding agent (Claude Code, Codex, ...) to
> understand, deploy, benchmark and develop Evolving Infra. It reads [`AGENTS.md`](AGENTS.md) for
> the rules and the map of the code, and follows a [skill](skills/README.md) for each task.

---

https://github.com/user-attachments/assets/1e97febe-fc77-41a2-8489-5ec518034fc9

Evolving Infra is an LLM serving system that adapts itself to the agent workload **purely online**,
with **no offline profiling**. Serving coding, math and computer-use agents with GLM-5.2 and Kimi K2.6
on up to 256 GB300 GPUs, it reduces mean end-to-end latency by up to **4.1×** and P95 time to
first token by up to **14×** compared with [NVIDIA Dynamo](https://github.com/ai-dynamo/dynamo),
with up to **2.7×** its throughput.

<p align="center">
  <img alt="Lost KV reuse, mean end-to-end latency and P95 time to first token of Dynamo and Evolving Infra on Putnam (GLM-5.2), Claude Code (GLM-5.2) and OSWorld (Kimi K2.6), at three concurrency levels each" src="docs/assets/main-results.png" width=90%>
  <br><sub>Math (Putnam), coding (Claude Code) and computer-use (OSWorld) agents, three concurrency levels each. Lower is better.</sub>
</p>

## About

Evolving Infra adapts online through three designs:

1. **Decouple** compute allocation from KV cache management, so online adaptation is cheap: a node
   switches between prefill and decode **in seconds, without a restart**, and its KV cache stays in
   a host-memory pool that every node can read.
2. **Predict** the prefill and decode load of agents with a **cost model** that covers
   **sub-agents and context management**. The planner uses it to match the prefill/decode split to
   the workload, and the router to place each request.
3. **Manage KV** with an **agent-aware distributed KV manager**: signals from agent context
   management drive KV transfer and eviction, so it **evicts** the KV that no agent branch needs,
   such as histories replaced by compaction and the context of finished sub-agents, and **keeps**
   the KV that agents will reuse.

### Overview

<p align="center">
  <img alt="Evolving Infra architecture" src="docs/assets/architecture.png" width=80%>
</p>

The router sends each request to a prefill node and a decode node. The planner moves nodes
between the two groups (dashed arrow). KV stays in shared host memory while an agent branch still
uses it. [Architecture](docs/architecture.md) describes the request path.

## Getting Started

Evolving Infra is set up and run by your coding agent (Claude Code, Codex, ...): each task below
is a [skill](skills/README.md) that the agent follows step by step, checking each step and
reporting what it ran. Every component is in the runtime image, built for x86_64 (H200, B300)
and aarch64 (GB300): `docker.io/weili0234/evolving-infra:v0.1.0`.

For **Kimi K3.1 Pro**, use the [Kimi deployment skill](skills/launch-kimi-k31-pro-gb300/SKILL.md).
It checks out [`release/kimi-k3.1-pro` in the Weili-0234 fork](https://github.com/Weili-0234/EvolvingInfra/tree/release/kimi-k3.1-pro) separately.
Build the [Kimi ARM64 image](https://github.com/Weili-0234/EvolvingInfra/blob/c4846f68d0f67f9cc1485bf47261f288061529b6/docker/README.md#kimi-k31-pro-on-gb300) from that revision.

### Serve an agent with a model

1. **Deploy the model.** Ask your agent: "Deploy `<model>` on `<hosts>` with Evolving Infra,
   following `skills/deploy-stack/SKILL.md`." Give it the model directory, the hosts and how
   commands reach them (a shell on each, or a scheduler). It inspects the machines, writes a
   config when the model or GPU has no example, starts the stack and checks that it answers. For
   a coding-agent harness, have it use the config of [`examples/agents`](examples/agents/README.md)
   for your model, which adds the tool-call parsers.
2. **Connect the agent.** Ask your agent:
   - **Pi, Claude Code or Codex**: "Run `<harness>` on our Evolving Infra stack at
     `<router url>`, following `skills/connect-harness/SKILL.md`." Each has a launch script; the
     harness's own settings do not change.
   - **Any other harness** (OpenCode, Aider, an in-house CLI, ...): "Add a launch script for
     `<harness>`, following `skills/add-harness/SKILL.md`." It finds which API the harness
     sends, writes `examples/agents/<harness>.sh` and checks it with one prompt and one tool call.
   - **Your own agent's code**: "Connect our agent to Evolving Infra, following
     `skills/connect-agent/SKILL.md`." Its requests then carry agent identities, so the KV cache
     of its live branches is kept.

### Reproduce the paper

Ask your agent: "Reproduce the paper's Claude Code result on our Slurm cluster, following
`skills/run-benchmark/SKILL.md`." Give it the workload (Claude Code, Putnam or OSWorld), the
Slurm account and partition, the image, the model directory and a directory every node sees. A
run holds nine GPU nodes for about two hours. The workloads and the paper's results are in
[benchmarks/](benchmarks/README.md).

When a run does not start, fails a request or scores below the reference, ask it to follow
`skills/diagnose-run/SKILL.md`.

## Repository layout

Evolving Infra separates control plane, shared KV memory, and symmetric compute into clean, decoupled directories built around **DeepSeek-V4.1**, **DeepSeek-V4**, **GLM-5.2**, and **GLM-5.3**:

| Directory | What it contains |
|---|---|
| [`evolving_infra/router/core/`](evolving_infra/router/core/README.md) | Rust prefill-time router (`sgl-router`): `cost(q, c)`, `TieredSptf`, global queue, role API, session refcounts |
| [`evolving_infra/router/frontend/`](evolving_infra/router/frontend/README.md), [`evolving_infra/router/indexer/`](evolving_infra/router/indexer/README.md), [`evolving_infra/router/client/`](evolving_infra/router/client/__init__.py) | Tokenizer service, cluster KV directory, Python Agent SDK |
| [`evolving_infra/planner/`](evolving_infra/planner/README.md) | Online iteration-time model fitting & adaptive P/D split planner |
| [`evolving_infra/memory/`](evolving_infra/memory/README.md) | Decoupled Shared KV Memory tier: Mooncake GPUDirect IB RDMA Shared L2 (`MooncakeDirectLinker`, standalone C++ `segment.py`), `UnifiedRadixCache`, SWA checkpoint/replay, `D→P` delta sharing, agent-aware branch retention, host dedup pools |
| [`evolving_infra/engine/`](evolving_infra/engine/README.md) | Lean CUDA symmetric P/D execution engine (`decoupled_engine`) scoped strictly to `DeepSeek-V4.1`, `DeepSeek-V4`, `GLM-5.2`, and `GLM-5.3` ([what we changed](evolving_infra/engine/CHANGES.md)) |
| [`evolving_infra/launch/`](evolving_infra/launch/__main__.py), [`examples/`](examples/README.md) | `evolving-infra serve`; hardware & model configs (`gb300/`, `h200/`, `slurm/`, `modal/`) |
| [`AGENTS.md`](AGENTS.md), [`skills/`](skills/) | Agent-native instructions and operational skills for coding agents |
| [`benchmarks/`](benchmarks/README.md) | Agent trace replay, run checks, reference results |
| [`docker/`](docker/README.md) | Runtime image |

## Contributing

<p align="center"><img src="docs/assets/community-meme.jpg" alt="inferenceRSI" width="720"></p>

We welcome contributions, and we recommend making them with a coding agent:

- Use Claude Opus 5.5, GPT-6 Astra or a stronger model.
- Point the agent at [`AGENTS.md`](AGENTS.md): the contribution rules, the repository map and
  the commands to build and test.
- Before opening a pull request, have the agent run the
  [`check-pr`](skills/check-pr/SKILL.md) skill. It checks the change and fills
  the pull request template: claims, the evidence for each, and the root cause of a fix.
- Attach the agent's session transcript to your pull request, so
  reviewers can see how the change was made and checked. Scrub it first:
  `python tools/scrub_transcript.py <session file>` replaces tokens, e-mail addresses, home
  directories and the names you give it, and reports any string that still looks like a secret.
- For a larger change, open an issue first.

### Community

Join the InferenceRSI community to discuss the project, on [Discord](https://discord.gg/UEffTj99N) or in the WeChat group:

<p align="center"><a href="https://discord.gg/UEffTj99N"><img src="https://img.shields.io/badge/Discord-Inference--RSI-5865F2.svg?logo=discord&logoColor=white" alt="Join the Inference-RSI Discord"></a></p>

<p align="center"><img src="docs/assets/wechat-group.jpg" alt="InferenceRSI WeChat group QR code (valid until 11/23)" width="240"></p>

## Citation

If you use Evolving Infra, please cite the [paper](https://arxiv.org/abs/2611.12304):

```bibtex
@misc{kang2026evolvinginfraagentadaptivellm,
  title={Evolving Infra: Agent-Adaptive LLM Serving at Scale},
  author={Hao Kang and Weili Xu and Ziyang Li and Zheng Du and Hanchen Li and Tian Xia and Song Bian and Tushar Krishna and Huizi Mao and Ion Stoica and Song Han},
  year={2026},
  eprint={2611.12304},
  archivePrefix={arXiv},
  primaryClass={cs.DC},
  url={https://arxiv.org/abs/2611.12304},
}
```

## License

MIT ([LICENSE](LICENSE)). The engine (`evolving_infra/engine/`, from SGLang v0.5.23) and the router core
(`evolving_infra/router/core/`, from SGLang commit `9a489f8d2f`) are derived from SGLang and, with
Trie (`benchmarks/trie/`), stay under the Apache License 2.0 in their own LICENSE files;
[NOTICE](NOTICE) lists every included third-party work.
