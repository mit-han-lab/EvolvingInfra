# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: Apache-2.0
# Adapted from DeepInfer deepinfer/model_executor/eplb/policy.py@a679bb8 (Apache License 2.0):
# rebalance_experts_global and _batch_greedy_indices, with the comments translated and EI's
# return convention. The algorithm is unchanged.
"""DeepInfer's EPLB placement (``--eplb-algorithm deepinfer_global``).

Unlike DeepSeek's open-source EPLB, which balances the load summed over the
statistics window, it balances the per-step peaks of the window:

1. Redundant replicas go one at a time to the logical expert whose next replica
   lowers the per-step maximum per-replica load the most, summed over the steps.
2. All physical replicas, heaviest first, are then packed onto the ranks so that
   the per-step maximum rank load, summed over the steps, stays lowest.

Terms: a logical expert is one of the model's experts; a physical expert is one
replica of it placed on a GPU (``num_logical + num_redundant`` in total).
"""

from typing import Tuple

import torch


def _batch_greedy_indices(
    tokens_per_expert: torch.Tensor,
    physical_to_logical_map: torch.Tensor,
    logical_count: torch.Tensor,
    capacity: int,
) -> torch.Tensor:
    """Pack the physical experts onto the ranks, heaviest first.

    tokens_per_expert: ``[num_steps, num_moe_layers, num_logical_experts]``.
    physical_to_logical_map: ``[num_moe_layers, num_physical_experts]``.
    logical_count: ``[num_moe_layers, num_logical_experts]``, the replicas per expert.
    capacity: physical experts per rank.

    Returns ``[num_moe_layers, num_physical_experts]``: per layer a permutation of
    the physical slots; each run of ``capacity`` entries is one rank's experts.
    """
    weights = tokens_per_expert.sum(dim=0, dtype=torch.float32) / logical_count
    # Replicas by their total load per replica, descending; equal loads keep the
    # original slot order.
    physical_experts = physical_to_logical_map.to(torch.int64)
    physical_order = weights.gather(-1, physical_experts).argsort(
        dim=-1, descending=True, stable=True
    )
    expert_order = physical_experts.gather(-1, physical_order)
    vectors = tokens_per_expert.permute(1, 2, 0).to(
        dtype=torch.float32, memory_format=torch.contiguous_format, copy=True
    )
    vectors.div_(logical_count.unsqueeze(-1))

    num_layers, _, num_steps = vectors.shape
    num_physical = physical_order.size(1)
    assert num_physical % capacity == 0, f"{num_physical=} {capacity=}"
    num_ranks = num_physical // capacity
    # Each layer is placed independently: assign its physical experts to ranks so
    # that sum over steps of (max over ranks of the rank's load in that step) is as
    # small as possible. Greedy: try the next expert on every rank and keep the
    # rank that gives the lowest objective.
    loads = vectors.new_zeros((num_layers, num_ranks, num_steps))
    peaks = vectors.new_zeros((num_layers, num_steps))
    occupancy = torch.zeros(
        (num_layers, num_ranks), dtype=torch.int64, device=vectors.device
    )
    candidates = torch.empty_like(loads)
    scores = vectors.new_empty((num_layers, num_ranks))
    indices = torch.empty_like(physical_order)
    layers = torch.arange(num_layers, device=vectors.device)
    for job_index in range(num_physical):
        experts = expert_order[:, job_index]
        vector = vectors[layers, experts]
        # candidates[layer][j][step]: rank j's load in each step with this expert
        # on it; the max with the peaks gives each step's maximum rank load.
        torch.add(loads, vector.unsqueeze(1), out=candidates)
        torch.maximum(candidates, peaks.unsqueeze(1), out=candidates)
        torch.sum(candidates, dim=-1, out=scores)
        # Full ranks are excluded; argmin takes the lowest rank id among ties.
        scores.masked_fill_(occupancy == capacity, float("inf"))
        rank = scores.argmin(dim=-1)
        occupied = occupancy[layers, rank]
        indices[layers, rank * capacity + occupied] = physical_order[:, job_index]
        occupancy[layers, rank] = occupied + 1
        updated = loads[layers, rank] + vector
        loads[layers, rank] = updated
        torch.maximum(peaks, updated, out=peaks)
    return indices


def rebalance_experts_global(
    tokens_per_expert: torch.Tensor,
    num_physical_experts: int,
    num_local_physical_experts: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Replicate the hot logical experts, then balance every replica over the GPUs.

    tokens_per_expert: ``[num_steps, num_moe_layers, num_logical_experts]``.

    Returns:
        physical_to_logical_map: ``[num_moe_layers, num_physical_experts]``;
        logical_to_physical_map: ``[num_moe_layers, num_logical_experts,
        num_redundant_experts + 1]``, -1 padded;
        logical_count: ``[num_moe_layers, num_logical_experts]``, replicas per expert.
    """
    _, num_moe_layers, num_logical_experts = tokens_per_expert.shape
    num_redundant_experts = num_physical_experts - num_logical_experts
    device = tokens_per_expert.device

    physical_to_logical_map = torch.empty(
        num_moe_layers, num_physical_experts, dtype=torch.int, device=device
    )
    logical_to_physical_map = torch.full(
        (num_moe_layers, num_logical_experts, num_redundant_experts + 1),
        -1,
        dtype=torch.int,
        device=device,
    )
    logical_count = torch.ones(
        num_moe_layers, num_logical_experts, dtype=torch.int, device=device
    )

    # Start: the first num_logical_experts slots hold the logical experts, the rest
    # the redundant replicas.
    arange_layers = torch.arange(num_moe_layers, dtype=torch.int, device=device)
    arange_logical = torch.arange(num_logical_experts, dtype=torch.int, device=device)
    physical_to_logical_map[:, :num_logical_experts] = arange_logical
    logical_to_physical_map[:, :, 0] = arange_logical

    # Greedy replication, one replica per round. score[..., j] is expert j's load
    # per replica now, score_added the same with one more replica. Replacing the
    # argmax's score by its score_added makes values[..., j] the maximum per-replica
    # load if j gets the replica (for j other than the argmax the maximum does not
    # change). Summed over the steps, the argmin is the expert to replicate.
    tokens_per_expert_all_diff = tokens_per_expert + arange_logical * 1e-4
    for i in range(num_redundant_experts):
        # The values in score must differ from each other (hence the offsets).
        score = tokens_per_expert_all_diff / logical_count
        score_added = tokens_per_expert / (logical_count + 1)
        values, indices = score.max(-1, keepdim=True)
        values = values.expand_as(score).contiguous()
        score.scatter_(-1, indices, score_added.gather(-1, indices))
        values.scatter_(-1, indices, score.max(-1, keepdim=True).values)
        # [num_moe_layers]: the logical expert replicated this round.
        redundancy_indices = values.sum(0).argmin(-1)

        physical_index = num_logical_experts + i  # the slot of this round's replica
        physical_to_logical_map[:, physical_index] = redundancy_indices
        redundancy_count = logical_count.gather(
            -1, redundancy_indices.unsqueeze(-1)
        ).squeeze(-1)
        logical_to_physical_map[arange_layers, redundancy_indices, redundancy_count] = (
            physical_index
        )
        logical_count[arange_layers, redundancy_indices] += 1

    if num_local_physical_experts > 1:
        assert num_physical_experts % num_local_physical_experts == 0
        indices = _batch_greedy_indices(
            tokens_per_expert,
            physical_to_logical_map,
            logical_count,
            num_local_physical_experts,
        )
        physical_to_logical_map = physical_to_logical_map.gather(-1, indices)
        # indices.argsort maps each old slot to its new slot; remap the slot ids in
        # logical_to_physical_map with it (-1 set to 0 meanwhile, then restored).
        mask = logical_to_physical_map == -1
        logical_to_physical_map[mask] = 0
        logical_to_physical_map = (
            indices.argsort(-1)
            .gather(
                -1,
                logical_to_physical_map.view(num_moe_layers, -1).to(torch.int64),
            )
            .view_as(logical_to_physical_map)
            .to(torch.int)
        )
        logical_to_physical_map[mask] = -1

    return physical_to_logical_map, logical_to_physical_map, logical_count


def rebalance_experts(
    tokens_per_expert: torch.Tensor,
    num_physical_experts: int,
    num_local_physical_experts: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """EI's algorithm interface (``eplb_algorithms.rebalance_experts``).

    Returns ``(physical_to_logical_map, logical_to_physical_map, logical_count)``
    as int64, the dtype the other algorithms return. DeepInfer does not use expert
    groups or the node topology: the whole EP group is one set of ranks.
    """
    physical_to_logical_map, logical_to_physical_map, logical_count = (
        rebalance_experts_global(
            tokens_per_expert.float(),
            num_physical_experts,
            num_local_physical_experts,
        )
    )
    return (
        physical_to_logical_map.long(),
        logical_to_physical_map.long(),
        logical_count.long(),
    )
