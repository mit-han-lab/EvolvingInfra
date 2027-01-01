---
name: launch-kimi-k31-pro-gb300
description: Select the Kimi K3.1 Pro release and deploy it on 48 GB300 GPUs with FlashStates and natural DFlash2. Use when serving Kimi K3.1 Pro or checking cross-worker state recovery on GB300.
---

# Serve Kimi K3.1 Pro on 48 GB300 GPUs

Keep the current checkout intact. The [Kimi release branch](https://github.com/Weili-0234/EvolvingInfra/tree/release/kimi-k3.1-pro)
lives in the **Weili-0234 fork**. Use its engine, ARM64 image, presets and verification commands together.

## Scope

- **Reads**: `docs/kimi-k31-pro-gb300.md` and the release checkout described below.
- **Writes**: nothing in this checkout.
- **Never changes**: `evolving_infra/` or `examples/` on main. The Kimi runtime lives on its release branch.
- **Outside the repository**: confirm the clone, any image build and the 48-GPU allocation with the owner before use. Store run logs in a fresh shared directory.

## Inputs

- An unused checkout directory, a matching ARM64 image or a Linux ARM64 build host with at least 150 GiB free.
- Read-only Kimi K3.1 Pro and DFlash2 Preview v2 model directories, a shared work directory and an ordered list of 12 four-GPU GB300 nodes on one fabric.
- Choose normal serving or cross-worker recovery. Use the simulated preset only for an explicitly requested benchmark.

## Steps

### 1. Select the release

Set `KIMI_DIR` to an unused directory and run the following in Bash. The checkout pins
[the tested commit](https://github.com/Weili-0234/EvolvingInfra/commit/c4846f68d0f67f9cc1485bf47261f288061529b6) even if the branch advances.

```bash
set -euo pipefail
: "${KIMI_DIR:?}"
SOURCE_SHA=c4846f68d0f67f9cc1485bf47261f288061529b6
test ! -e "$KIMI_DIR"
git clone --single-branch --branch release/kimi-k3.1-pro \
  https://github.com/Weili-0234/EvolvingInfra.git "$KIMI_DIR"
cd "$KIMI_DIR"
git checkout --detach "$SOURCE_SHA"
test "$(git rev-parse HEAD)" = "$SOURCE_SHA"
test -z "$(git status --porcelain)"
test -s skills/launch-kimi-k31-pro-gb300/SKILL.md
test -s examples/gb300/kimi-k31-pro-16p32d-cross-layout.yaml
```

**Check**: stop on a missing branch, a revision mismatch or missing files. Keep this shell
in the release directory. Follow the [release launch guide](https://github.com/Weili-0234/EvolvingInfra/blob/c4846f68d0f67f9cc1485bf47261f288061529b6/skills/launch-kimi-k31-pro-gb300/SKILL.md) from step 2.

### 2. Match the runtime and layout

Use the [ARM64 build instructions](https://github.com/Weili-0234/EvolvingInfra/blob/c4846f68d0f67f9cc1485bf47261f288061529b6/docker/README.md#kimi-k31-pro-on-gb300)
and [preflight](https://github.com/Weili-0234/EvolvingInfra/blob/c4846f68d0f67f9cc1485bf47261f288061529b6/benchmarks/k31_pro/README.md#build-and-preflight) from that checkout. Verify the image revision
and checksum before launching. Use two TP8 prefill workers and one TP32 decode worker.
Preserve the server's host order in the client roster. Supply both sets of weights.

**Check**: confirm four GPUs per node, the model mounts and the release preflight result.
Resolve the actual YAML settings before reporting them. The tested cross-layout preset
uses `unit_lru`, `unit_agent_ref=true` and `unit_supersede_lag=1`. Leave the preset unchanged.
The effective master settings are `unit_supersede_keep=0` and `unit_endpoint_retention=false`.

### 3. Verify live serving

For normal serving, use step 3 in the release checkout. Before starting, resolve
`config.json` and the weight shards for **both** models inside the container.
For multi-hop symlinks, add read-only mounts for the intermediate and final
target directories at their expected paths. Check that the resulting links
resolve from the container's model directories. The recovery wrapper handles
common symlink layouts automatically.

From a second shell on the same allocation, use the
[normal serving probe](../../docs/kimi-k31-pro-gb300.md#normal-serving-probe)
once the router is ready. A short response can finish before the first
acceptance sample. Keep the service isolated from other requests during the probe.

**Check**: confirm readiness, 12 mounted segments, live generation and the probe's
exit status. Record target and draft graph and eager counts. Check the engine
logs for Rust TreeCore initialization on workers 0, 1 and 2 and confirm the native
library mappings while running. Stop the stack after collecting the evidence.

### 4. Check cross-worker recovery when requested

Use a separate allocation and a fresh work directory. Follow step 4 of the
release guide with its independent reference input. The wrapper starts its own
stack. Keep all strict flags intact and follow the
[recovery checks](../../docs/kimi-k31-pro-gb300.md#cross-worker-recovery).
Record the wrapper exit code even when individual checks pass.

**Check**: distinguish the TP8 comparison, natural DFlash2 and cross-worker
recovery. Verify the publication precedes the second worker's reads. Report
early requests separately. Use matched parallelism for numerical comparisons.

## Returns

Report the revision, image digest, layout, preset, readiness and generation results,
fallback counts, and any verified suffix reuse. Keep
[controlled replay measurements](../../docs/kimi-k31-pro-gb300.md) separate from live results.
