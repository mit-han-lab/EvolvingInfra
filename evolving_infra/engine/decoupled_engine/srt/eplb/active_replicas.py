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
lowers the per-step peak most, assign replicas against the per-step peak rank
load), restricted to the replicas each rank holds and its kernel can address.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import torch

# DeepGEMM Mega MoE: the symmetric buffer holds at most this many experts over
# the EP group (MegaMoESignals::kNumMaxExperts, checked on the host when the
# buffer is sized), and above this many per rank the kernel gives its epilogue
# fewer registers (kUseMoreEpilogueRegisters).
MEGA_MOE_MAX_EXPERTS = 2048
MEGA_MOE_MAX_EXPERTS_PER_RANK_FAST = 64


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

    ``physical_to_logical_map``: ``[layers, physical]``; ``load``: ``[layers, logical]``.
    """
    third = rows_per_rank // 3
    if third == 0:
        return physical_to_logical_map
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


def _candidate_slots(
    physical_to_logical_map: torch.Tensor, layout: ActiveLayout, num_logical: int
) -> torch.Tensor:
    """``[layers, logical, ranks]``: the addressable slot of each logical expert
    on each rank (its first one), -1 where the rank has none."""
    num_layers, num_physical = physical_to_logical_map.shape
    device = physical_to_logical_map.device
    slots = torch.full(
        (num_layers, num_logical, layout.ep_size), -1, dtype=torch.int64, device=device
    )
    addressable = layout.addressable(device="cpu").tolist()
    layers = torch.arange(num_layers, device=device)
    p2l = physical_to_logical_map.to(torch.int64)
    for slot in reversed(range(num_physical)):
        if addressable[slot]:
            slots[layers, p2l[:, slot], slot // layout.rows_per_rank] = slot
    return slots


class _Assignment:
    """Active replicas being placed, layer by layer in parallel, against the
    per-step rank loads (``[layers, ranks, steps]``)."""

    def __init__(self, slots: torch.Tensor, vectors: torch.Tensor, capacity: int):
        num_layers, num_logical, ranks = slots.shape
        device = slots.device
        self.slots, self.vectors, self.capacity = slots, vectors, capacity
        self.candidate = slots >= 0
        steps = vectors.shape[-1]
        self.loads = vectors.new_zeros((num_layers, ranks, steps))
        self.peaks = vectors.new_zeros((num_layers, steps))
        self.occupancy = torch.zeros((num_layers, ranks), dtype=torch.int64, device=device)
        self.holds = torch.zeros((num_layers, num_logical, ranks), dtype=torch.bool, device=device)
        self.count = torch.zeros((num_layers, num_logical), dtype=vectors.dtype, device=device)
        max_replicas = int(self.candidate.sum(-1).max())
        self.active = torch.full(
            (num_layers, num_logical, max_replicas), -1, dtype=torch.int64, device=device
        )

    def room(self) -> torch.Tensor:
        """``[layers, logical]``: a rank that addresses the expert, does not run
        it yet and has a free slot."""
        free = (self.occupancy < self.capacity).unsqueeze(1)
        return (self.candidate & ~self.holds & free).any(-1)

    def place(self, layers: torch.Tensor, experts: torch.Tensor, vector: torch.Tensor):
        """Add one replica of ``experts`` (one per layer in ``layers``), carrying
        ``vector`` (``[n, steps]``), on the rank that keeps the per-step peak
        lowest, the least loaded one among ties. Returns which layers placed it."""
        loads = self.loads[layers]
        scores = torch.maximum(
            loads + vector.unsqueeze(1), self.peaks[layers].unsqueeze(1)
        ).sum(-1)
        feasible = (
            self.candidate[layers, experts]
            & ~self.holds[layers, experts]
            & (self.occupancy[layers] < self.capacity)
        )
        scores.masked_fill_(~feasible, float("inf"))
        best = scores.min(-1, keepdim=True).values
        tie = scores <= best * (1 + 1e-6)
        rank = loads.sum(-1).masked_fill(~tie, float("inf")).argmin(-1)
        rows = torch.arange(len(layers), device=layers.device)
        placed = feasible[rows, rank]
        layers, experts, rank, vector = layers[placed], experts[placed], rank[placed], vector[placed]
        replica = self.count[layers, experts].long()
        self.active[layers, experts, replica] = self.slots[layers, experts, rank]
        self.count[layers, experts] += 1
        self.holds[layers, experts, rank] = True
        self.occupancy[layers, rank] += 1
        self.loads[layers, rank] += vector
        self.peaks[layers] = torch.maximum(self.peaks[layers], self.loads[layers, rank])
        return placed

    def share(self, layers: torch.Tensor, experts: torch.Tensor) -> torch.Tensor:
        """Re-split each expert's load over one more replica: its current
        replicas carry less; returns the new replica's share."""
        count = self.count[layers, experts].unsqueeze(-1)
        full = self.vectors[layers, experts]
        shrink = full / count - full / (count + 1)
        self.loads[layers] -= self.holds[layers, experts].unsqueeze(-1) * shrink.unsqueeze(1)
        self.peaks[layers] = self.loads[layers].max(1).values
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
    for a balanced start without statistics (and then no extra replicas).

    Returns ``(active_map [layers, logical, max_replicas], num_valid [layers,
    logical])``, int32, -1 padded. First every logical expert gets one replica,
    the experts with the fewest addressable ranks first, then the heaviest.
    Then each extra replica goes, as in DeepSeek's EPLB, to the expert whose
    next replica lowers the per-step maximum per-replica load the most, among
    the experts that still have a rank with room.
    """
    num_layers = physical_to_logical_map.shape[0]
    device = physical_to_logical_map.device
    slots = _candidate_slots(physical_to_logical_map, layout, num_logical_experts)
    num_candidates = (slots >= 0).sum(-1)
    if not bool((num_candidates > 0).all()):
        raise ValueError("Some logical experts are on no rank's addressable rows")
    if tokens_per_expert is None:
        tokens = torch.ones((1, num_layers, num_logical_experts), device=device)
        num_extra_replicas = 0
    else:
        tokens = tokens_per_expert.to(device=device, dtype=torch.float32)
    vectors = tokens.permute(1, 2, 0).contiguous()  # [layers, logical, steps]
    state = _Assignment(slots, vectors, layout.slots_per_rank)
    layers = torch.arange(num_layers, device=device)

    load = tokens.sum(0)
    order = (num_candidates.to(load.dtype) * (load.max() + 1) - load).argsort(
        dim=-1, stable=True
    )
    # First replicas fill every rank evenly, so each rank keeps a free slot for
    # an extra replica of a hot expert held elsewhere; a layout too tight for
    # that falls back to the full slot count.
    even_share = min(math.ceil(num_logical_experts / layout.ep_size), layout.slots_per_rank)
    for job in range(num_logical_experts):
        experts = order[:, job]
        state.capacity = even_share
        placed = state.place(layers, experts, vectors[layers, experts])
        if not bool(placed.all()):
            state.capacity = layout.slots_per_rank
            left = layers[~placed]
            placed_left = state.place(left, experts[left], vectors[left, experts[left]])
            if not bool(placed_left.all()):
                raise ValueError(
                    f"No addressable rank has room for a logical expert: "
                    f"{layout.slots_per_rank} active experts per rank are too few"
                )
    state.capacity = layout.slots_per_rank

    # Distinct values make the per-step argmax unique.
    tie_break = torch.arange(num_logical_experts, device=device, dtype=tokens.dtype) * 1e-4
    distinct = tokens + tie_break
    for _ in range(num_extra_replicas):
        room = state.room()
        if not bool(room.any()):
            break
        # The per-step peak among the experts that can still take a replica: an
        # expert without room keeps its load whatever gets replicated.
        blocked = ~room.unsqueeze(0)
        count = state.count
        score = (distinct / count).masked_fill(blocked, float("-inf"))
        score_added = (tokens / (count + 1)).masked_fill(blocked, float("-inf"))
        values, indices = score.max(-1, keepdim=True)
        values = values.expand_as(score).contiguous()
        score.scatter_(-1, indices, score_added.gather(-1, indices))
        values.scatter_(-1, indices, score.max(-1, keepdim=True).values)
        total = values.sum(0).masked_fill(~room, float("inf"))
        choice = total.argmin(-1)
        live = torch.isfinite(total[layers, choice])
        idx, experts = layers[live], choice[live]
        state.place(idx, experts, state.share(idx, experts))
    return state.active.to(torch.int32), state.count.to(torch.int32)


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
