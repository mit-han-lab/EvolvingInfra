# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: Apache-2.0
# The planner is adapted from DeepInfer deepinfer/model_executor/eplb/policy.py@a679bb8
# (Apache License 2.0): rebalance_experts_global's replica greedy and _batch_greedy_indices'
# placement objective, constrained to a fixed base placement.
"""Redundant rows of a node placement (``--ep-redundant-experts-mode runtime``).

Every GPU of a node holds its *base rows*, each logical expert once per node and
the same rows on every node and in every engine, followed by R *redundant rows*.
A redundant row holds a copy of an expert whose base row is on another GPU of the
same node, at most one replica of an expert per GPU. EPLB rewrites the redundant
rows from the live load; the base rows never change, so a rewrite copies weights
inside a node only and a role switch never moves weights.

The planner runs on the CPU (NumPy) on the statistics window summed into a few
buckets of consecutive steps, as the active-replica builder does. It follows
DeepInfer's EPLB with the base pinned:

1. Replica counts: one extra replica at a time to the expert whose next replica
   lowers the per-bucket maximum per-replica load the most, summed over the
   buckets (at most one replica per GPU).
2. Placement: the base replicas stay on their GPUs; the copies, heaviest first,
   each go to the GPU with a free redundant row (and no replica of that expert)
   that minimizes the per-bucket maximum GPU load, summed over the buckets.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np


def split_node_map(
    node_map: np.ndarray, num_gpus: int, num_redundant: int
) -> Tuple[np.ndarray, np.ndarray]:
    """One node's ``[layers, gpus * rows]`` map → base ``[layers, gpus, rows - R]``
    and redundant ``[layers, gpus, R]`` rows (each GPU: base rows, then R)."""
    layers, slots = node_map.shape
    assert slots % num_gpus == 0, f"{slots=} {num_gpus=}"
    per_gpu = np.asarray(node_map).reshape(layers, num_gpus, slots // num_gpus)
    split = per_gpu.shape[-1] - num_redundant
    return per_gpu[..., :split], per_gpu[..., split:]


def compose_node_map(base: np.ndarray, redundant: np.ndarray) -> np.ndarray:
    """Inverse of ``split_node_map``: ``[layers, gpus * rows]``."""
    layers, num_gpus, _ = base.shape
    return np.concatenate([base, redundant], axis=-1).reshape(layers, -1)


def base_gpu_of(base: np.ndarray, num_logical: int) -> np.ndarray:
    """``[layers, logical]``: the GPU holding each expert's base row. Checks that
    the base holds every logical expert exactly once."""
    layers, num_gpus, rows = base.shape
    experts = base.reshape(layers, -1)
    if not all(np.array_equal(np.sort(experts[layer]), np.arange(num_logical)) for layer in range(layers)):
        raise ValueError("The base rows must hold every logical expert exactly once per node")
    gpu = np.repeat(np.arange(num_gpus), rows)
    out = np.empty((layers, num_logical), dtype=np.int64)
    np.put_along_axis(out, experts.astype(np.int64), np.broadcast_to(gpu, experts.shape), axis=1)
    return out


def trivial_redundant_rows(base_gpu: np.ndarray, num_gpus: int, num_redundant: int) -> np.ndarray:
    """Rows without statistics: GPU g copies the first R experts of GPU g + 1's
    base (by expert id), so every copy is of an expert held by another GPU."""
    layers, num_logical = base_gpu.shape
    rows = np.empty((layers, num_gpus, num_redundant), dtype=np.int64)
    for layer in range(layers):
        for gpu in range(num_gpus):
            donor = (gpu + 1) % num_gpus
            experts = np.flatnonzero(base_gpu[layer] == donor)[:num_redundant]
            rows[layer, gpu] = experts
    return rows


def plan_redundant_rows(
    tokens: np.ndarray, base_gpu: np.ndarray, current: np.ndarray
) -> np.ndarray:
    """The next redundant rows of one node.

    tokens: ``[buckets, layers, logical]`` loads (tokens per expert).
    base_gpu: ``[layers, logical]``, from ``base_gpu_of``.
    current: ``[layers, gpus, R]``, the rows held now (-1: none). A copy that stays
    on its GPU keeps its row, so only rows whose expert changes are copied.
    Returns ``[layers, gpus, R]`` int64.
    """
    tokens = np.asarray(tokens, dtype=np.float64)
    layers, num_gpus, num_redundant = current.shape
    if num_redundant == 0:
        return current.copy()
    if num_gpus < 2:
        raise ValueError("Redundant rows need two GPUs or more per node")
    counts = _replica_counts(tokens, num_gpus * num_redundant, max_replicas=num_gpus)
    placed = _place_copies(tokens, base_gpu, counts, current, num_redundant)
    return _assign_rows(placed, current, tokens.sum(0), base_gpu)


def _replica_counts(tokens: np.ndarray, num_copies: int, max_replicas: int) -> np.ndarray:
    """``[layers, logical]`` replicas per expert, DeepInfer's greedy
    (``rebalance_experts_global``) with at most ``max_replicas`` per expert."""
    buckets, layers, num_logical = tokens.shape
    counts = np.ones((layers, num_logical))
    # Distinct values make each bucket's argmax unique, as in DeepInfer.
    distinct = tokens + np.arange(num_logical) * 1e-4
    layer_of = np.broadcast_to(np.arange(layers), (buckets, layers))
    bucket_of = np.broadcast_to(np.arange(buckets)[:, None], (buckets, layers))
    for _ in range(num_copies):
        score = distinct / counts
        top = score.argmax(-1)  # [buckets, layers]
        peak = np.take_along_axis(score, top[..., None], -1)[..., 0]
        np.put_along_axis(score, top[..., None], -np.inf, -1)
        second = score.max(-1)
        added = tokens[bucket_of, layer_of, top] / (counts[layer_of, top] + 1)
        # Replicating a bucket's peak expert lowers that bucket's peak to its next
        # replica's share or to the bucket's second peak; any other expert leaves
        # the bucket's peak as it is (DeepInfer's values.sum(0).argmin).
        gain = np.zeros((layers, num_logical))
        np.add.at(gain, (layer_of, top), peak - np.maximum(added, second))
        gain[counts >= max_replicas] = -np.inf
        pick = gain.argmax(-1)
        counts[np.arange(layers), pick] += 1
    return counts


def _place_copies(
    tokens: np.ndarray,
    base_gpu: np.ndarray,
    counts: np.ndarray,
    current: np.ndarray,
    num_redundant: int,
) -> np.ndarray:
    """``[layers, logical, gpus]`` bool: the GPUs holding a copy, placed as
    DeepInfer's ``_batch_greedy_indices`` places replicas, with the base pinned."""
    buckets, layers, num_logical = tokens.shape
    num_gpus = current.shape[1]
    vectors = (tokens / counts).transpose(1, 2, 0)  # [layers, logical, buckets]
    on_base = base_gpu[..., None] == np.arange(num_gpus)  # [layers, logical, gpus]
    loads = np.einsum("leg,leb->lgb", on_base.astype(np.float64), vectors)
    peaks = loads.max(1)
    holds = on_base.copy()
    sticky = _holds_of(current, num_logical)
    occupancy = np.zeros((layers, num_gpus), dtype=np.int64)
    copies = np.zeros((layers, num_logical, num_gpus), dtype=bool)
    # The copies of each layer, heaviest per-replica load first (ties: expert id).
    totals = vectors.sum(-1)
    order = np.argsort(-totals, axis=-1, kind="stable")
    extra = (counts - 1).astype(np.int64)
    queue = [np.repeat(order[layer], extra[layer, order[layer]]) for layer in range(layers)]
    width = max(len(q) for q in queue)
    jobs = np.full((layers, width), -1, dtype=np.int64)
    for layer, q in enumerate(queue):
        jobs[layer, : len(q)] = q
    rows = np.arange(layers)
    for job in range(width):
        experts = jobs[:, job]
        live = experts >= 0
        experts = np.where(live, experts, 0)
        vector = vectors[rows, experts]  # [layers, buckets]
        scores = np.maximum(loads + vector[:, None, :], peaks[:, None, :]).sum(-1)
        feasible = live[:, None] & (occupancy < num_redundant) & ~holds[rows, experts]
        scores[~feasible] = np.inf
        gpu = _pick(scores, sticky[rows, experts], loads.sum(-1))
        placed = np.isfinite(scores[rows, gpu])
        idx, gpu, experts, vector = rows[placed], gpu[placed], experts[placed], vector[placed]
        copies[idx, experts, gpu] = True
        holds[idx, experts, gpu] = True
        occupancy[idx, gpu] += 1
        loads[idx, gpu] += vector
        peaks[idx] = np.maximum(peaks[idx], loads[idx, gpu])
    return copies


def _pick(scores: np.ndarray, sticky: np.ndarray, totals: np.ndarray) -> np.ndarray:
    """Per layer, the GPU with the lowest score; among ties a GPU that holds the
    copy already (no move), then the least loaded one, then the lowest id."""
    best = scores.min(-1, keepdims=True)
    ties = np.isfinite(scores) & (scores <= best * (1 + 1e-9))
    prefer = ties & sticky
    use = np.where(prefer.any(-1, keepdims=True), prefer, ties)
    key = np.where(use, totals, np.inf)
    return key.argmin(-1)


def _holds_of(current: np.ndarray, num_logical: int) -> np.ndarray:
    """``[layers, logical, gpus]`` bool: the copies the current rows hold."""
    layers, num_gpus, _ = current.shape
    out = np.zeros((layers, num_logical, num_gpus), dtype=bool)
    layer, gpu, _ = np.nonzero(current >= 0)
    out[layer, current[current >= 0], gpu] = True
    return out


def _assign_rows(
    copies: np.ndarray, current: np.ndarray, load: np.ndarray, base_gpu: np.ndarray
) -> np.ndarray:
    """Rows for the placed copies: a copy already on its GPU keeps its row; the
    others fill the freed rows. A row left without a copy (a copy that found no
    room) keeps a valid current expert, else gets the heaviest expert that has no
    replica on that GPU."""
    layers, num_gpus, num_redundant = current.shape
    out = np.full_like(current, -1)
    for layer in range(layers):
        order = np.argsort(-load[layer], kind="stable")
        for gpu in range(num_gpus):
            wanted = list(np.flatnonzero(copies[layer, :, gpu]))
            row = current[layer, gpu]
            for slot in range(num_redundant):
                if row[slot] >= 0 and row[slot] in wanted:
                    out[layer, gpu, slot] = row[slot]
                    wanted.remove(row[slot])
            held = set(out[layer, gpu][out[layer, gpu] >= 0].tolist())
            for slot in range(num_redundant):
                if out[layer, gpu, slot] >= 0:
                    continue
                if wanted:
                    out[layer, gpu, slot] = wanted.pop(0)
                elif (
                    row[slot] >= 0
                    and base_gpu[layer, row[slot]] != gpu
                    and row[slot] not in held
                ):
                    out[layer, gpu, slot] = row[slot]
                else:
                    out[layer, gpu, slot] = next(
                        e for e in order if base_gpu[layer, e] != gpu and e not in held
                    )
                held.add(int(out[layer, gpu, slot]))
    return out


def replica_fractions(node_map: np.ndarray, num_logical: int, num_gpus: int) -> np.ndarray:
    """``[layers, logical, gpus]``: the share of each expert's tokens each GPU of
    the node runs, an expert's tokens split evenly over its replicas."""
    layers, slots = node_map.shape
    gpu = np.repeat(np.arange(num_gpus), slots // num_gpus)
    out = np.zeros((layers, num_logical, num_gpus))
    for layer in range(layers):
        np.add.at(out[layer], (node_map[layer], gpu), 1.0)
    return out / out.sum(-1, keepdims=True)
