# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: Apache-2.0
"""Single-active-replica dispatch (``--ep-dispatch-algorithm active``).

Every logical expert dispatches only to its *active* replicas. All ranks hold
the same choice, so a logical expert's tokens from every rank land on the same
replica(s). Resident replicas that are not active get no tokens, and a MoE
kernel that skips empty experts (DeepGEMM Mega MoE schedules only the M blocks
that hold tokens) does not read their weights. Rebalancing chooses another
active set from the expert statistics; no weight moves.

Every rank runs at most ``slots_per_rank`` active replicas: each logical expert
once, plus extra replicas for the most loaded experts (by default one per rank,
as DeepSeek's EP decode layout keeps one redundant expert per GPU). The choice
follows DeepSeek's EPLB rebalancer (replicate the expert whose next replica
lowers the peak most, assign replicas against the peak rank load), over runs of
consecutive steps of the statistics window, restricted to the replicas each
rank holds and its kernel can address.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import torch

# DeepGEMM Mega MoE: the symmetric buffer holds at most this many experts over
# the EP group (MegaMoESignals::kNumMaxExperts, checked on the host when the
# buffer is sized), and above this many per rank the kernel gives its epilogue
# fewer registers (kUseMoreEpilogueRegisters).
MEGA_MOE_MAX_EXPERTS = 2048
MEGA_MOE_MAX_EXPERTS_PER_RANK_FAST = 64
# The statistics window's steps are summed into at most this many buckets: the
# map's cost grows with them, and a rebalance pauses every rank while rank 0
# computes it.
MAX_STEP_BUCKETS = 32


@dataclass(frozen=True)
class ActiveLayout:
    """Which resident rows each rank's MoE kernel addresses.

    Rank ``r`` addresses rows ``[offsets[r], offsets[r] + window)`` of its
    ``rows_per_rank`` resident experts. Every resident row is addressable on at
    least one rank; the active replicas are chosen among addressable rows.
    """

    ep_size: int
    ranks_per_node: int
    rows_per_rank: int
    window: int
    offsets: Tuple[int, ...]
    slots_per_rank: int

    @property
    def num_physical_experts(self) -> int:
        return self.ep_size * self.rows_per_rank

    @property
    def windowed(self) -> bool:
        return self.window < self.rows_per_rank

    def addressable(self, device=None) -> torch.Tensor:
        """``[num_physical_experts]`` bool: the slots inside their rank's window."""
        rows = torch.arange(self.rows_per_rank, device=device)
        offsets = torch.tensor(self.offsets, device=device).unsqueeze(1)
        return ((rows >= offsets) & (rows < offsets + self.window)).flatten()

    def window_ids(self, device=None) -> torch.Tensor:
        """``[num_physical_experts + 1]`` int64: physical slot -> id in the
        windowed expert space (``rank * window + row - offset``), -1 outside the
        windows. The extra last entry is -1, so a padded ``-1`` id stays -1."""
        slots = torch.arange(self.num_physical_experts, device=device)
        rank, row = slots // self.rows_per_rank, slots % self.rows_per_rank
        offsets = torch.tensor(self.offsets, device=device)[rank]
        ids = torch.where(
            self.addressable(device), rank * self.window + row - offsets, -1
        )
        return torch.cat([ids, ids.new_full((1,), -1)])


def resolve_active_layout(
    *,
    num_logical_experts: int,
    num_physical_experts: int,
    ep_size: int,
    nnodes: int,
    num_extra_replicas: int,
    mega_moe: bool,
    window_override: int = 0,
) -> ActiveLayout:
    """The windows and the active slots per rank for one placement.

    Without a kernel limit every row is addressable. With DeepGEMM Mega MoE
    (``mega_moe``) the window keeps the group within the kernel's expert limit,
    and within its fast epilogue where two nodes or more can still reach every
    row: rank ``r`` on an even node addresses rows ``[0, window)``, on an odd
    node ``[rows - window, rows)``, so two nodes reach every row when
    ``2 * window >= rows``. One node addresses all its rows, as without a node
    placement. ``window_override`` > 0 replaces the computed window.
    """
    if num_physical_experts % ep_size != 0:
        raise ValueError(f"{num_physical_experts=} is not a multiple of {ep_size=}")
    rows = num_physical_experts // ep_size
    ranks_per_node = ep_size // nnodes
    fast = MEGA_MOE_MAX_EXPERTS_PER_RANK_FAST
    if window_override > 0:
        window = min(window_override, rows)
    elif mega_moe:
        window = min(rows, MEGA_MOE_MAX_EXPERTS // ep_size)
        if nnodes >= 2 and window > fast and 2 * fast >= rows:
            window = fast
    else:
        window = rows
    if mega_moe and ep_size * window > MEGA_MOE_MAX_EXPERTS:
        raise ValueError(
            f"Mega MoE addresses at most {MEGA_MOE_MAX_EXPERTS} experts per EP group; "
            f"{ep_size} ranks x {window} rows is more"
        )
    if window == rows:
        offsets = (0,) * ep_size
    elif nnodes < 2 or 2 * window < rows:
        raise ValueError(
            f"A Mega MoE window of {window} of {rows} resident rows per rank leaves "
            f"rows no rank can address (needs 2 nodes or more and a window of at "
            f"least {math.ceil(rows / 2)})"
        )
    else:
        offsets = tuple(
            0 if (rank // ranks_per_node) % 2 == 0 else rows - window
            for rank in range(ep_size)
        )
    slots_per_rank = math.ceil((num_logical_experts + num_extra_replicas) / ep_size)
    return ActiveLayout(
        ep_size=ep_size,
        ranks_per_node=ranks_per_node,
        rows_per_rank=rows,
        window=window,
        offsets=offsets,
        slots_per_rank=slots_per_rank,
    )


def order_rows_by_load(
    physical_to_logical_map: torch.Tensor, load: torch.Tensor, rows_per_rank: int
) -> torch.Tensor:
    """Each rank's rows ordered for the Mega MoE windows of ``resolve_active_layout``.

    The most loaded third of a rank's experts goes to the middle rows, which the
    windows of every node address, so the hottest experts can take an extra active
    replica on any node. The rest is dealt between the first and the last third
    (first, last, last, first, ...), which the even and the odd nodes address, so
    both sides carry about the same load. The order depends only on the placement
    and the counts: engines given the same counts hold the same rows.

    ``physical_to_logical_map``: ``[layers, physical]``; ``load``: ``[layers, logical]``,
    on any device (the result is on the map's).
    """
    third = rows_per_rank // 3
    if third == 0:
        return physical_to_logical_map
    load = load.to(physical_to_logical_map.device)
    out = physical_to_logical_map.clone()
    num_layers, num_physical = physical_to_logical_map.shape
    rest = rows_per_rank - third
    first = [i for i in range(rest) if i % 4 in (0, 3)]
    last = [i for i in range(rest) if i % 4 in (1, 2)]
    for layer in range(num_layers):
        for start in range(0, num_physical, rows_per_rank):
            experts = physical_to_logical_map[layer, start : start + rows_per_rank]
            order = torch.argsort(
                load[layer, experts.long()], descending=True, stable=True
            )
            ranked = experts[order]
            others = ranked[third:]
            out[layer, start : start + rows_per_rank] = torch.cat(
                [others[first], ranked[:third], others[last]]
            )
    return out


def bucket_steps(tokens_per_expert: torch.Tensor, max_buckets: int = MAX_STEP_BUCKETS) -> torch.Tensor:
    """``[steps, layers, logical]`` summed over runs of consecutive steps into at
    most ``max_buckets`` buckets: the per-step peaks the map balances, at the
    resolution the map's cost allows (DeepSeek's EPLB keeps one bucket)."""
    if tokens_per_expert.shape[0] <= max_buckets:
        return tokens_per_expert
    return torch.stack(
        [chunk.sum(0) for chunk in torch.tensor_split(tokens_per_expert, max_buckets, dim=0)]
    )


def _candidate_slots(
    physical_to_logical_map: torch.Tensor, layout: ActiveLayout, num_logical: int
) -> np.ndarray:
    """``[layers, logical, ranks]``: the addressable slot of each logical expert
    on each rank (its first one), -1 where the rank has none."""
    p2l = physical_to_logical_map.detach().to("cpu", torch.int64)
    num_layers, num_physical = p2l.shape
    ranks = layout.ep_size
    slot = torch.arange(num_physical).expand(num_layers, -1)
    key = (torch.arange(num_layers).unsqueeze(1) * num_logical + p2l) * ranks + slot // layout.rows_per_rank
    keep = layout.addressable(device="cpu").expand(num_layers, -1)
    first = torch.full((num_layers * num_logical * ranks,), num_physical, dtype=torch.int64)
    first.scatter_reduce_(0, key[keep], slot[keep], reduce="amin")
    first[first == num_physical] = -1
    return first.view(num_layers, num_logical, ranks).numpy()


class _Assignment:
    """Active replicas being placed, layer by layer in parallel, against the
    per-bucket rank loads (``[layers, ranks, buckets]``). NumPy: the greedy runs
    hundreds of small steps, where torch's per-op cost dominates."""

    def __init__(self, slots: np.ndarray, vectors: np.ndarray, capacity: int):
        num_layers, num_logical, ranks = slots.shape
        self.slots, self.vectors, self.capacity = slots, vectors, capacity
        self.candidate = slots >= 0
        max_replicas = int(self.candidate.sum(-1).max())
        # The ranks that address each expert, in rank order, -1 padded: the only
        # ranks a replica can go to.
        order = np.argsort(~self.candidate, axis=-1, kind="stable")[..., :max_replicas]
        self.ranks = np.where(np.take_along_axis(self.candidate, order, -1), order, -1)
        buckets = vectors.shape[-1]
        self.loads = np.zeros((num_layers, ranks, buckets))
        self.peaks = np.zeros((num_layers, buckets))
        self.occupancy = np.zeros((num_layers, ranks), dtype=np.int64)
        self.holds = np.zeros((num_layers, num_logical, ranks), dtype=bool)
        self.count = np.zeros((num_layers, num_logical))
        self.active = np.full((num_layers, num_logical, max_replicas), -1, dtype=np.int64)

    def room(self) -> np.ndarray:
        """``[layers, logical]``: a rank that addresses the expert, does not run
        it yet and has a free slot."""
        free = (self.occupancy < self.capacity)[:, None, :]
        return (self.candidate & ~self.holds & free).any(-1)

    def place(self, layers: np.ndarray, experts: np.ndarray, vector: np.ndarray) -> np.ndarray:
        """Add one replica of ``experts`` (one per layer in ``layers``), carrying
        ``vector`` (``[n, buckets]``), on the rank that keeps the per-bucket peak
        lowest, the least loaded one among ties. Returns which layers placed it."""
        cand = self.ranks[layers, experts]  # [n, candidates]
        rank_of = np.maximum(cand, 0)
        rows = layers[:, None]
        loads = self.loads[rows, rank_of]  # [n, candidates, buckets]
        scores = np.maximum(loads + vector[:, None, :], self.peaks[layers][:, None, :]).sum(-1)
        feasible = (
            (cand >= 0)
            & ~self.holds[rows, experts[:, None], rank_of]
            & (self.occupancy[rows, rank_of] < self.capacity)
        )
        scores[~feasible] = np.inf
        best = scores.min(-1, keepdims=True)
        totals = loads.sum(-1)
        totals[~(scores <= best * (1 + 1e-6))] = np.inf
        pick = totals.argmin(-1)
        index = np.arange(len(layers))
        placed = feasible[index, pick]
        rank = rank_of[index, pick]
        layers, experts, rank, vector = layers[placed], experts[placed], rank[placed], vector[placed]
        replica = self.count[layers, experts].astype(np.int64)
        self.active[layers, experts, replica] = self.slots[layers, experts, rank]
        self.count[layers, experts] += 1
        self.holds[layers, experts, rank] = True
        self.occupancy[layers, rank] += 1
        self.loads[layers, rank] += vector
        self.peaks[layers] = np.maximum(self.peaks[layers], self.loads[layers, rank])
        return placed

    def share(self, layers: np.ndarray, experts: np.ndarray) -> np.ndarray:
        """Re-split each expert's load over one more replica: its current
        replicas carry less; returns the new replica's share."""
        count = self.count[layers, experts][:, None]
        full = self.vectors[layers, experts]
        shrink = full / count - full / (count + 1)
        self.loads[layers] -= self.holds[layers, experts][..., None] * shrink[:, None, :]
        self.peaks[layers] = self.loads[layers].max(1)
        return full / (count + 1)


def build_active_map(
    physical_to_logical_map: torch.Tensor,
    tokens_per_expert: Optional[torch.Tensor],
    layout: ActiveLayout,
    num_logical_experts: int,
    num_extra_replicas: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """The active replicas of every logical expert.

    ``physical_to_logical_map``: ``[layers, physical]``. ``tokens_per_expert``:
    ``[steps, layers, logical]`` from the expert-distribution recorder, or None
    for a balanced start without statistics (and then no extra replicas). The
    steps are summed into at most ``MAX_STEP_BUCKETS`` buckets (bucket_steps).

    Returns ``(active_map [layers, logical, max_replicas], num_valid [layers,
    logical])``, int32 on the device of ``physical_to_logical_map``, -1 padded.
    First every logical expert gets one replica, the experts with the fewest
    addressable ranks first, then the heaviest. Then each extra replica goes, as
    in DeepSeek's EPLB, to the expert whose next replica lowers the per-bucket
    maximum per-replica load the most, among the experts that still have a rank
    with room. Runs on the CPU.
    """
    num_layers = physical_to_logical_map.shape[0]
    device = physical_to_logical_map.device
    slots = _candidate_slots(physical_to_logical_map, layout, num_logical_experts)
    num_candidates = (slots >= 0).sum(-1)
    if not (num_candidates > 0).all():
        raise ValueError("Some logical experts are on no rank's addressable rows")
    if tokens_per_expert is None:
        tokens = np.ones((1, num_layers, num_logical_experts))
        num_extra_replicas = 0
    else:
        tokens = bucket_steps(tokens_per_expert.detach()).to("cpu", torch.float64).numpy()
    vectors = np.ascontiguousarray(tokens.transpose(1, 2, 0))  # [layers, logical, buckets]
    state = _Assignment(slots, vectors, layout.slots_per_rank)
    layers = np.arange(num_layers)

    load = tokens.sum(0)
    order = np.argsort(num_candidates * (load.max() + 1) - load, axis=-1, kind="stable")
    # First replicas fill every rank evenly, so each rank keeps a free slot for
    # an extra replica of a hot expert held elsewhere; a layout too tight for
    # that falls back to the full slot count.
    even_share = min(math.ceil(num_logical_experts / layout.ep_size), layout.slots_per_rank)
    for job in range(num_logical_experts):
        experts = order[:, job]
        state.capacity = even_share
        placed = state.place(layers, experts, vectors[layers, experts])
        if not placed.all():
            state.capacity = layout.slots_per_rank
            left = layers[~placed]
            if not state.place(left, experts[left], vectors[left, experts[left]]).all():
                raise ValueError(
                    f"No addressable rank has room for a logical expert: "
                    f"{layout.slots_per_rank} active experts per rank are too few"
                )
    state.capacity = layout.slots_per_rank

    # Distinct values make the per-bucket argmax unique.
    distinct = tokens + np.arange(num_logical_experts) * 1e-4
    in_bucket = np.broadcast_to(layers, tokens.shape[:2])  # [buckets, layers]: the layer index
    for _ in range(num_extra_replicas):
        room = state.room()
        if not room.any():
            break
        # Per bucket, the peak per-replica load among the experts that can still
        # take a replica (one without room keeps its load whatever gets
        # replicated). Replicating the bucket's peak expert lowers that bucket's
        # peak to its next replica's share or to the bucket's second peak; any
        # other expert leaves the bucket's peak as it is. Each expert's summed
        # peaks are therefore the summed peaks minus its buckets' drops.
        score = np.where(room[None], distinct / state.count, -np.inf)
        top = score.argmax(-1)
        peak = np.take_along_axis(score, top[..., None], -1)[..., 0]
        np.put_along_axis(score, top[..., None], -np.inf, -1)
        second = score.max(-1)
        added = tokens[np.arange(tokens.shape[0])[:, None], in_bucket, top] / (state.count[in_bucket, top] + 1)
        drop = np.where(np.isfinite(peak), np.maximum(second, added) - peak, 0.0)
        total = np.repeat(peak.sum(0)[:, None], num_logical_experts, axis=1)
        np.add.at(total, (in_bucket, top), drop)
        total[~room] = np.inf  # also every layer whose experts all lack room (peak -inf)
        choice = total.argmin(-1)
        live = np.isfinite(total[layers, choice])
        idx, experts = layers[live], choice[live]
        state.place(idx, experts, state.share(idx, experts))
    return (
        torch.from_numpy(state.active).to(device=device, dtype=torch.int32),
        torch.from_numpy(state.count).to(device=device, dtype=torch.int32),
    )


def describe_active_replicas(
    active_map: torch.Tensor,
    num_valid: torch.Tensor,
    tokens_per_expert: torch.Tensor,
    layout: ActiveLayout,
) -> str:
    """One log line: active experts per rank, extra replicas, and the rank load
    max/mean of the statistics window (summed over its steps, mean over layers)."""
    num_layers = active_map.shape[0]
    valid = active_map >= 0
    ranks = torch.where(valid, active_map.long() // layout.rows_per_rank, 0)
    per_rank = torch.zeros((num_layers, layout.ep_size), dtype=torch.int64, device=active_map.device)
    per_rank.scatter_add_(1, ranks.flatten(1), valid.flatten(1).long())
    tokens = tokens_per_expert.to(device=active_map.device, dtype=torch.float32).sum(0)
    replica_load = (tokens / num_valid.clamp(min=1)).unsqueeze(-1).expand_as(ranks) * valid
    rank_load = torch.zeros((num_layers, layout.ep_size), device=active_map.device)
    rank_load.scatter_add_(1, ranks.flatten(1), replica_load.flatten(1))
    balance = (rank_load.max(-1).values / rank_load.mean(-1).clamp(min=1e-6)).mean()
    extra = int(num_valid.sum()) - num_valid.numel()
    return (
        f"experts/rank {int(per_rank.min())}-{int(per_rank.max())} "
        f"(window {layout.window} of {layout.rows_per_rank} rows), "
        f"extra replicas {extra / num_layers:.1f}/layer, "
        f"rank load max/mean {float(balance):.3f}"
    )
