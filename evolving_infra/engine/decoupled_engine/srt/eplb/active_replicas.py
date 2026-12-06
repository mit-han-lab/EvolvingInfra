# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: Apache-2.0
# resolve_num_extra_experts is adapted from DeepInfer
# deepinfer/model_executor/eplb/__init__.py@a679bb8 (Apache License 2.0).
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
rank holds. Any resident replica can be active.

When the MoE kernel cannot address every resident row (DeepGEMM Mega MoE over
an EP24 group of 96 rows per rank), it addresses ``slots_per_rank`` *active
slots* per rank instead: each rank copies its active rows into an active-slot
store (``layers/moe/mega_moe.py``), ``active_slot_ids`` numbers the kernel's
experts (``rank * slots_per_rank + slot``), and ``active_kernel_map`` is the
active map in those ids, for a gate that dispatches to them directly.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import torch

# DeepGEMM Mega MoE: the symmetric buffer's signal block holds per-expert
# counters for at most this many experts over the EP group, and this many per
# rank (MegaMoESignals::kNumMaxExperts / kNumMaxExpertsPerRank, asserted on the
# host when the buffer is sized).
MEGA_MOE_MAX_EXPERTS = 2048
MEGA_MOE_MAX_EXPERTS_PER_RANK = 512
# The statistics window's steps are summed into at most this many buckets: the
# map's cost grows with them, and a rebalance pauses every rank while rank 0
# computes it.
MAX_STEP_BUCKETS = 32


@dataclass(frozen=True)
class ActiveLayout:
    """What each rank's MoE kernel addresses.

    Every resident row (``rows_per_rank`` per rank) can hold an active replica,
    and every rank runs at most ``slots_per_rank`` of them. With ``store`` the
    kernel addresses those active slots rather than the resident rows: each rank
    copies its active rows into ``slots_per_rank`` slots.
    """

    ep_size: int
    rows_per_rank: int
    slots_per_rank: int
    store: bool

    @property
    def num_physical_experts(self) -> int:
        return self.ep_size * self.rows_per_rank

    @property
    def kernel_experts_per_rank(self) -> int:
        """The experts per rank the MoE kernel addresses."""
        return self.slots_per_rank if self.store else self.rows_per_rank


def resolve_active_layout(
    *,
    num_logical_experts: int,
    num_physical_experts: int,
    ep_size: int,
    num_extra_replicas: int,
    mega_moe: bool,
    force_store: bool = False,
) -> ActiveLayout:
    """The active slots per rank of one placement, and whether the kernel needs
    the active-slot store.

    A rank runs ``ceil((logical + extra) / ep_size)`` active replicas at most.
    DeepGEMM Mega MoE (``mega_moe``) addresses at most ``MEGA_MOE_MAX_EXPERTS``
    experts over the group and ``MEGA_MOE_MAX_EXPERTS_PER_RANK`` per rank; when
    the resident rows exceed either, it addresses the active slots (the store).
    ``force_store`` uses the store whenever the slots are fewer than the rows.
    """
    if num_physical_experts % ep_size != 0:
        raise ValueError(f"{num_physical_experts=} is not a multiple of {ep_size=}")
    rows = num_physical_experts // ep_size
    slots = math.ceil((num_logical_experts + num_extra_replicas) / ep_size)
    store = False
    if mega_moe:
        too_many = (
            ep_size * rows > MEGA_MOE_MAX_EXPERTS or rows > MEGA_MOE_MAX_EXPERTS_PER_RANK
        )
        store = (too_many or force_store) and slots < rows
        addressed = slots if store else rows
        if ep_size * addressed > MEGA_MOE_MAX_EXPERTS or addressed > MEGA_MOE_MAX_EXPERTS_PER_RANK:
            raise ValueError(
                f"Mega MoE addresses at most {MEGA_MOE_MAX_EXPERTS} experts per EP group and "
                f"{MEGA_MOE_MAX_EXPERTS_PER_RANK} per rank; {ep_size} ranks x {addressed} is more"
            )
    return ActiveLayout(
        ep_size=ep_size,
        rows_per_rank=rows,
        slots_per_rank=min(slots, rows) if store else slots,
        store=store,
    )


def resolve_num_extra_experts(
    num_logical_experts: int, min_num_extra_experts: int, ep_size: int
) -> int:
    """At least ``min_num_extra_experts`` extra replicas, and as many more as make
    the active experts a multiple of ``ep_size``, so every rank fills its
    ``slots_per_rank``: 40 for the DSpark draft's 128 experts over EP24 (7 per
    rank), 24 for DeepSeek-V4.1-Flash's 384."""
    padding = -(num_logical_experts + min_num_extra_experts) % ep_size
    return min_num_extra_experts + padding


def assign_active_slots(active_map: torch.Tensor, layout: ActiveLayout) -> torch.Tensor:
    """``[layers, ep_size, slots_per_rank]`` int64 on the CPU: the resident row
    each active slot of each rank holds, the rank's active rows in increasing
    order, then -1 for free slots. A pure function of the active map, so every
    rank computes the same slots.

    ``active_map``: ``[layers, logical, X]`` physical ids, -1 padded."""
    active = active_map.detach().to("cpu", torch.int64).numpy()
    num_layers = active.shape[0]
    ep_size, rows, slots = layout.ep_size, layout.rows_per_rank, layout.slots_per_rank
    held = np.zeros((num_layers, ep_size, rows), dtype=bool)
    layer, _, _ = np.nonzero(active >= 0)
    physical = active[active >= 0]
    held[layer, physical // rows, physical % rows] = True
    if int(held.sum(-1).max(initial=0)) > slots:
        raise ValueError(f"A rank runs more active replicas than its {slots} active slots")
    out = np.full((num_layers, ep_size, slots), -1, dtype=np.int64)
    layer, rank, row = np.nonzero(held)  # rows in increasing order per (layer, rank)
    slot = np.cumsum(held, axis=-1)[layer, rank, row] - 1
    out[layer, rank, slot] = row
    return torch.from_numpy(out)


def active_slot_ids(slots: torch.Tensor, layout: ActiveLayout, device=None) -> torch.Tensor:
    """``[layers, num_physical_experts + 1]`` int64: physical id -> the kernel's
    expert id (``rank * slots_per_rank + slot``) for an active row, -1 for the
    others. The extra last entry is -1, so a padded ``-1`` id stays -1."""
    slots = slots.numpy()
    num_layers, ep_size, per_rank = slots.shape
    ids = np.full((num_layers, layout.num_physical_experts + 1), -1, dtype=np.int64)
    layer, rank, slot = np.nonzero(slots >= 0)
    ids[layer, rank * layout.rows_per_rank + slots[layer, rank, slot]] = rank * per_rank + slot
    ids = torch.from_numpy(ids)
    return ids if device is None else ids.to(device)


def active_kernel_map(active_map: torch.Tensor, slot_ids: torch.Tensor) -> torch.Tensor:
    """``[layers, logical, X]`` int32: the active map in the kernel's expert ids
    (``slot_ids`` of ``active_slot_ids``), -1 padded like ``active_map``."""
    padding = slot_ids.shape[1] - 1  # the -1 entry
    index = torch.where(active_map >= 0, active_map.long(), padding)
    return slot_ids.gather(1, index.flatten(1)).view(active_map.shape).to(torch.int32)


def active_slot_physical_ids(slots: torch.Tensor, layout: ActiveLayout, device=None) -> torch.Tensor:
    """``[layers, ep_size * slots_per_rank]`` int64: the physical id of the row in
    each of the kernel's experts; a free slot names its rank's first row (it
    receives no tokens, so it counts nothing)."""
    rank = torch.arange(layout.ep_size).view(1, -1, 1)
    ids = (rank * layout.rows_per_rank + slots.clamp(min=0)).flatten(1)
    return ids if device is None else ids.to(device)


def replicas_by_expert(
    physical_to_logical_map: torch.Tensor, num_logical_experts: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Each logical expert's slots in slot order: ``(slots [layers, logical,
    most replicas], counts [layers, logical])``, int64 on the CPU, -1 padded.
    One stable sort per layer: O(layers x slots)."""
    p2l = physical_to_logical_map.to("cpu", torch.int64)
    num_layers, num_physical = p2l.shape
    order = torch.argsort(p2l, dim=1, stable=True)
    experts = torch.gather(p2l, 1, order)
    counts = torch.zeros(num_layers, num_logical_experts, dtype=torch.int64)
    counts.scatter_add_(1, p2l, torch.ones_like(p2l))
    starts = counts.cumsum(1) - counts
    position = torch.arange(num_physical).expand(num_layers, -1) - torch.gather(
        starts, 1, experts
    )
    slots = torch.full(
        (num_layers, num_logical_experts, int(counts.max())), -1, dtype=torch.int64
    )
    rows = torch.arange(num_layers).unsqueeze(1).expand(-1, num_physical)
    slots[rows, experts, position] = order
    return slots, counts


def all_replicas_active_map(
    physical_to_logical_map: torch.Tensor, num_logical_experts: int, width: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Every replica active: ``(active_map [layers, logical, width], num_valid
    [layers, logical])``, int32 on the CPU, each expert's slots in order, -1
    padded. ``width`` bounds the replicas of an expert (one per GPU of a node)."""
    slots, counts = replicas_by_expert(physical_to_logical_map, num_logical_experts)
    if slots.shape[-1] > width:
        raise ValueError(
            f"An expert has {slots.shape[-1]} replicas; the active map holds {width}"
        )
    active = torch.full((*counts.shape, width), -1, dtype=torch.int32)
    active[..., : slots.shape[-1]] = slots.to(torch.int32)
    return active, counts.to(torch.int32)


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
    """``[layers, logical, ranks]``: the resident slot of each logical expert on
    each rank (its first one), -1 where the rank has none."""
    p2l = physical_to_logical_map.detach().to("cpu", torch.int64)
    num_layers, num_physical = p2l.shape
    ranks = layout.ep_size
    slot = torch.arange(num_physical).expand(num_layers, -1)
    key = (torch.arange(num_layers).unsqueeze(1) * num_logical + p2l) * ranks + slot // layout.rows_per_rank
    first = torch.full((num_layers * num_logical * ranks,), num_physical, dtype=torch.int64)
    first.scatter_reduce_(0, key.flatten(), slot.flatten(), reduce="amin")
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
        # The ranks that hold each expert, in rank order, -1 padded: the only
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
        """``[layers, logical]``: a rank that holds the expert, does not run it
        yet and has a free slot."""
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
    ranks holding them first, then the heaviest. Then each extra replica goes, as
    in DeepSeek's EPLB, to the expert whose next replica lowers the per-bucket
    maximum per-replica load the most, among the experts that still have a rank
    with room. Runs on the CPU.
    """
    num_layers = physical_to_logical_map.shape[0]
    device = physical_to_logical_map.device
    slots = _candidate_slots(physical_to_logical_map, layout, num_logical_experts)
    num_candidates = (slots >= 0).sum(-1)
    if not (num_candidates > 0).all():
        raise ValueError("Some logical experts are on no rank's resident rows")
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
                    f"No rank holding a logical expert has room for it: "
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


def _quarter_hall_feasible_delta(
    rem_by_q: np.ndarray,
    free_by_q: np.ndarray,
    xq_free_by_q: np.ndarray,
    bg: int,
    rq: int,
    delta_xq: int,
) -> bool:
    """Exact necessary & sufficient quarter-level feasibility after placing one
    replica of base quarter ``bg`` on a rank in quarter ``rq`` whose effective
    cross-quarter capacity decreases by ``delta_xq`` (0 or 1).

    With maximal home matching (shortcutting any ``p -> q -> r`` transit),
    every exporter quarter (``rem_q > free_q``) must ship ``rem_q - free_q``
    jobs to importer quarters (``free_q > rem_q``), each of which can accept at
    most ``min(xq_free_q, free_q - rem_q)`` cross-quarter jobs. Because
    exporters and importers are disjoint, a valid assignment of all remaining
    jobs exists iff ``sum_q max(0, rem_q - free_q) <= sum_q min(xq_q, max(0, free_q - rem_q))``.
    """
    export_need = 0
    import_cap = 0
    for q in range(len(rem_by_q)):
        rem_q = int(rem_by_q[q]) - (1 if q == bg else 0)
        free_q = int(free_by_q[q]) - (1 if q == rq else 0)
        if rem_q > free_q:
            export_need += rem_q - free_q
        elif free_q > rem_q:
            xq_q = int(xq_free_by_q[q]) - (delta_xq if q == rq else 0)
            import_cap += min(xq_q, free_q - rem_q)
    return export_need <= import_cap


def _assign_node_redundant_rows(
    wanted_xq: list[int],
    current_row: np.ndarray,
    order: np.ndarray,
    base_gpu_layer: np.ndarray,
    gpu: int,
) -> np.ndarray:
    """Assign a GPU's ``R`` redundant rows stickily around ``wanted_xq``.

    Preserves existing slots for experts that remain wanted (zero copy), fills
    newly wanted experts into vacated slots, and keeps valid non-duplicate
    existing entries in any leftover slots so unnecessary copies are skipped.
    """
    num_redundant = len(current_row)
    out = np.full(num_redundant, -1, dtype=np.int64)
    remaining = list(wanted_xq)
    for slot in range(num_redundant):
        cur = int(current_row[slot])
        if cur >= 0 and cur in remaining:
            out[slot] = cur
            remaining.remove(cur)
    held = {int(x) for x in out if x >= 0}
    for slot in range(num_redundant):
        if out[slot] >= 0:
            continue
        if remaining:
            expert = remaining.pop(0)
        else:
            cur = int(current_row[slot])
            if cur >= 0 and int(base_gpu_layer[cur]) != gpu and cur not in held:
                expert = cur
            else:
                expert = next(
                    int(e)
                    for e in order
                    if int(base_gpu_layer[int(e)]) != gpu and int(e) not in held
                )
        out[slot] = expert
        held.add(expert)
    return out


def build_active_map_with_redundant_rows(
    physical_to_logical_map: torch.Tensor,
    tokens_per_expert: torch.Tensor,
    layout: ActiveLayout,
    num_logical_experts: int,
    num_extra_replicas: int,
    num_gpus_per_node: int,
    num_redundant_per_rank: int,
    active_width: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Jointly plan each node's intra-node redundant rows and the EP group's
    active replicas (``SGLANG_OPT_DECODE_NODE_REDUNDANT_ROW_REWRITE``).

    Base rows (the first ``rows_per_rank - num_redundant_per_rank`` rows of
    every GPU, identical across nodes) are never modified. Each rank may run up
    to ``num_redundant_per_rank`` active experts whose base row lives on another
    GPU of its own node; those experts are placed in the rank's redundant rows
    and copied strictly intra-node via ``NodeShuffle``.

    Returns ``(new_physical_to_logical_map, active_map, num_valid)`` on the
    device of ``physical_to_logical_map``, with ``active_map`` padded to
    ``active_width`` (matching the fixed in-place CUDA-graph buffer).
    """
    from decoupled_engine.srt.eplb import redundant_rows

    device = physical_to_logical_map.device
    p2l_dtype = physical_to_logical_map.dtype
    p2l_cpu = physical_to_logical_map.detach().to("cpu", torch.int64).numpy()
    num_layers, num_physical = p2l_cpu.shape
    ep_size = layout.ep_size
    rows_per_rank = layout.rows_per_rank
    slots_per_rank = layout.slots_per_rank
    if ep_size % num_gpus_per_node != 0:
        raise ValueError(f"{ep_size=} is not a multiple of {num_gpus_per_node=}")
    nnodes = ep_size // num_gpus_per_node
    base_rows = rows_per_rank - num_redundant_per_rank
    if num_redundant_per_rank <= 0 or base_rows <= 0:
        raise ValueError(
            f"Invalid redundant-row geometry: {rows_per_rank=}, {num_redundant_per_rank=}"
        )

    p2l_4d = p2l_cpu.reshape(num_layers, nnodes, num_gpus_per_node, rows_per_rank)
    base = p2l_4d[:, :, :, :base_rows]
    current_red = p2l_4d[:, :, :, base_rows:]
    base_unit = base[:, 0]
    for node_idx in range(1, nnodes):
        if not np.array_equal(base[:, node_idx], base_unit):
            raise ValueError(
                "Multi-node redundant-row rewrite requires identical base rows on every node"
            )
    base_gpu = redundant_rows.base_gpu_of(base_unit, num_logical_experts)
    base_local_slot = np.empty((num_layers, num_logical_experts), dtype=np.int64)
    for l_idx in range(num_layers):
        for g_idx in range(num_gpus_per_node):
            base_local_slot[l_idx, base_unit[l_idx, g_idx]] = np.arange(base_rows)

    tokens = bucket_steps(tokens_per_expert.detach()).to("cpu", torch.float64).numpy()
    num_buckets = tokens.shape[0]
    max_rep = min(ep_size, active_width)
    effective_extra = min(
        num_extra_replicas,
        max(0, ep_size * slots_per_rank - num_logical_experts),
        max(0, num_logical_experts * (max_rep - 1)),
    )
    counts = redundant_rows._replica_counts(
        tokens, effective_extra, max_replicas=max_rep
    )
    vectors = (tokens / counts).transpose(1, 2, 0)  # [layers, logical, buckets]
    totals = vectors.sum(-1)  # [layers, logical]
    gpu_of = np.arange(ep_size) % num_gpus_per_node

    new_p2l_4d = p2l_4d.copy()
    active_out = np.full(
        (num_layers, num_logical_experts, active_width), -1, dtype=np.int64
    )
    num_valid_out = np.zeros((num_layers, num_logical_experts), dtype=np.int64)

    from decoupled_engine.srt.environ import envs

    fast_plan = bool(envs.SGLANG_OPT_EPLB_FAST_PLAN.get())
    if fast_plan:
        is_xq_by_bg = [gpu_of != q for q in range(num_gpus_per_node)]
        tmp_loads = np.empty((ep_size, num_buckets), dtype=np.float64)
        scores_buf = np.empty(ep_size, dtype=np.float64)
        hall_ok_buf = np.empty(ep_size, dtype=bool)
        gpu_of_list = gpu_of.tolist()

    for l_idx in range(num_layers):
        bg_layer = base_gpu[l_idx]
        cur_red_2d = current_red[l_idx].reshape(ep_size, num_redundant_per_rank)
        sticky = np.zeros((num_logical_experts, ep_size), dtype=bool)
        for r_idx in range(ep_size):
            for e_cur in cur_red_2d[r_idx]:
                if e_cur >= 0:
                    sticky[int(e_cur), r_idx] = True

        # Place multi-replica experts before single-replica experts (each group
        # descending by per-replica load) so ``holds[e, r]`` can never run out
        # of distinct ranks at the tail, even on uniform or all-zero layers.
        order = np.lexsort(
            (-totals[l_idx], -(counts[l_idx] > 1).astype(np.int64))
        )
        loads = np.zeros((ep_size, num_buckets), dtype=np.float64)
        load_totals = np.zeros(ep_size, dtype=np.float64)
        peaks = np.zeros(num_buckets, dtype=np.float64)
        occ = np.zeros(ep_size, dtype=np.int64)
        xq = np.zeros(ep_size, dtype=np.int64)
        holds = np.zeros((num_logical_experts, ep_size), dtype=bool)

        rem_by_q = np.zeros(num_gpus_per_node, dtype=np.int64)
        for e_idx in range(num_logical_experts):
            rem_by_q[int(bg_layer[e_idx])] += int(counts[l_idx, e_idx])
        free_by_q = np.full(num_gpus_per_node, nnodes * slots_per_rank, dtype=np.int64)
        xq_free_by_q = np.full(
            num_gpus_per_node,
            nnodes * min(slots_per_rank, num_redundant_per_rank),
            dtype=np.int64,
        )
        if fast_plan:
            rem_q_list = rem_by_q.tolist()
            free_q_list = free_by_q.tolist()
            xq_q_list = xq_free_by_q.tolist()

        assigned_ranks: list[list[int]] = [[] for _ in range(num_logical_experts)]
        rank_xq_experts: list[list[int]] = [[] for _ in range(ep_size)]
        feasible_layer = True

        for e_np in order:
            e_idx = int(e_np)
            c_e = int(counts[l_idx, e_idx])
            bg = int(bg_layer[e_idx])
            v = vectors[l_idx, e_idx]
            e_total = float(totals[l_idx, e_idx])
            is_xq = is_xq_by_bg[bg] if fast_plan else (gpu_of != bg)
            for _ in range(c_e):
                cand = (occ < slots_per_rank) & (~holds[e_idx]) & (
                    (~is_xq) | (xq < num_redundant_per_rank)
                )
                if not cand.any():
                    feasible_layer = False
                    break
                if fast_plan:
                    # O(1) exact Hall slack check: removing 1 job from bg and 1 free slot
                    # (+ <=1 xq slot) from rq changes (export_need - import_cap) by <= 2.
                    base_export = 0
                    base_import = 0
                    for q in range(num_gpus_per_node):
                        rq_rem = rem_q_list[q]
                        rq_free = free_q_list[q]
                        if rq_rem > rq_free:
                            base_export += rq_rem - rq_free
                        elif rq_free > rq_rem:
                            xq_q = xq_q_list[q]
                            diff_q = rq_free - rq_rem
                            base_import += xq_q if xq_q < diff_q else diff_q
                    if base_export + 2 <= base_import:
                        elig = cand
                    else:
                        hall_ok_buf.fill(False)
                        for rq_val in range(num_gpus_per_node):
                            if rq_val != bg:
                                exp_n = 0
                                imp_c = 0
                                for q in range(num_gpus_per_node):
                                    rq_rem = rem_q_list[q] - (1 if q == bg else 0)
                                    rq_free = free_q_list[q] - (1 if q == rq_val else 0)
                                    if rq_rem > rq_free:
                                        exp_n += rq_rem - rq_free
                                    elif rq_free > rq_rem:
                                        xq_q = xq_q_list[q] - (1 if q == rq_val else 0)
                                        diff_q = rq_free - rq_rem
                                        imp_c += xq_q if xq_q < diff_q else diff_q
                                if exp_n <= imp_c:
                                    hall_ok_buf |= cand & (gpu_of == rq_val)
                            else:
                                for d_val in (0, 1):
                                    exp_n = 0
                                    imp_c = 0
                                    for q in range(num_gpus_per_node):
                                        rq_rem = rem_q_list[q] - (1 if q == bg else 0)
                                        rq_free = free_q_list[q] - (1 if q == rq_val else 0)
                                        if rq_rem > rq_free:
                                            exp_n += rq_rem - rq_free
                                        elif rq_free > rq_rem:
                                            xq_q = xq_q_list[q] - (d_val if q == rq_val else 0)
                                            diff_q = rq_free - rq_rem
                                            imp_c += xq_q if xq_q < diff_q else diff_q
                                    if exp_n <= imp_c:
                                        if d_val == 1:
                                            hall_ok_buf |= (
                                                cand
                                                & (gpu_of == rq_val)
                                                & ((slots_per_rank - occ) <= (num_redundant_per_rank - xq))
                                            )
                                        else:
                                            hall_ok_buf |= (
                                                cand
                                                & (gpu_of == rq_val)
                                                & ((slots_per_rank - occ) > (num_redundant_per_rank - xq))
                                            )
                        elig = hall_ok_buf if hall_ok_buf.any() else cand

                    np.add(loads, v[None, :], out=tmp_loads)
                    np.maximum(tmp_loads, peaks[None, :], out=tmp_loads)
                    np.sum(tmp_loads, axis=-1, out=scores_buf)
                    scores_buf[~elig] = np.inf
                    best = float(scores_buf.min())
                    thresh = best * (1.0 + 1e-6)
                    ties = np.isfinite(scores_buf) & (scores_buf <= thresh)
                    home_ties = ties & (~is_xq)
                    if home_ties.any():
                        pool = home_ties
                    else:
                        sticky_ties = ties & sticky[e_idx]
                        pool = sticky_ties if sticky_ties.any() else ties
                    pool_idx = np.flatnonzero(pool)
                    if len(pool_idx) == 1:
                        pick = int(pool_idx[0])
                    else:
                        best_p = int(pool_idx[0])
                        best_lt = float(load_totals[best_p])
                        best_occ = int(occ[best_p])
                        for p_np in pool_idx[1:]:
                            p_i = int(p_np)
                            lt_i = float(load_totals[p_i])
                            occ_i = int(occ[p_i])
                            if lt_i < best_lt or (lt_i == best_lt and occ_i < best_occ):
                                best_p = p_i
                                best_lt = lt_i
                                best_occ = occ_i
                        pick = best_p

                    rq = gpu_of_list[pick]
                    old_cap = min(int(slots_per_rank - occ[pick]), int(num_redundant_per_rank - xq[pick]))
                    occ[pick] += 1
                    holds[e_idx, pick] = True
                    if rq != bg:
                        xq[pick] += 1
                        rank_xq_experts[pick].append(e_idx)
                    new_cap = min(int(slots_per_rank - occ[pick]), int(num_redundant_per_rank - xq[pick]))
                    rem_q_list[bg] -= 1
                    free_q_list[rq] -= 1
                    xq_q_list[rq] -= old_cap - new_cap
                    loads[pick] += v
                    load_totals[pick] += e_total
                    np.maximum(peaks, loads[pick], out=peaks)
                    assigned_ranks[e_idx].append(pick)
                    continue

                # Exact Hall feasibility depends only on (rq, delta_xq):
                # for rq != bg, delta_xq is always 1; for rq == bg, 0 or 1.
                rem_slots_arr = slots_per_rank - occ
                rem_xq_arr = num_redundant_per_rank - xq
                delta_arr = np.where(is_xq, 1, (rem_slots_arr <= rem_xq_arr).astype(np.int64))
                hall_ok = np.zeros(ep_size, dtype=bool)
                for rq_val in range(num_gpus_per_node):
                    q_mask = cand & (gpu_of == rq_val)
                    if not q_mask.any():
                        continue
                    if rq_val != bg:
                        if _quarter_hall_feasible_delta(
                            rem_by_q, free_by_q, xq_free_by_q, bg, rq_val, 1
                        ):
                            hall_ok |= q_mask
                    else:
                        for d_val in (0, 1):
                            d_mask = q_mask & (delta_arr == d_val)
                            if d_mask.any() and _quarter_hall_feasible_delta(
                                rem_by_q, free_by_q, xq_free_by_q, bg, rq_val, d_val
                            ):
                                hall_ok |= d_mask
                elig = hall_ok if hall_ok.any() else cand

                scores = np.maximum(loads + v[None, :], peaks[None, :]).sum(-1)
                scores[~elig] = np.inf
                best = float(scores.min())
                ties = np.isfinite(scores) & (scores <= best * (1.0 + 1e-6))
                # Tie-break: (1) home quarter (uses 0 redundant rows),
                # (2) sticky redundant row (0 copy), (3) lowest total load.
                home_ties = ties & (~is_xq)
                if home_ties.any():
                    pool = home_ties
                else:
                    sticky_ties = ties & sticky[e_idx]
                    pool = sticky_ties if sticky_ties.any() else ties
                pool_idx = np.flatnonzero(pool)
                if len(pool_idx) == 1:
                    pick = int(pool_idx[0])
                else:
                    lt = loads[pool_idx].sum(-1)
                    pick = int(pool_idx[int(np.lexsort((occ[pool_idx], lt))[0])])

                rq = int(gpu_of[pick])
                old_cap = min(int(slots_per_rank - occ[pick]), int(num_redundant_per_rank - xq[pick]))
                occ[pick] += 1
                holds[e_idx, pick] = True
                if rq != bg:
                    xq[pick] += 1
                    rank_xq_experts[pick].append(e_idx)
                new_cap = min(int(slots_per_rank - occ[pick]), int(num_redundant_per_rank - xq[pick]))
                rem_by_q[bg] -= 1
                free_by_q[rq] -= 1
                xq_free_by_q[rq] -= old_cap - new_cap
                loads[pick] += v
                peaks = np.maximum(peaks, loads[pick])
                assigned_ranks[e_idx].append(pick)
            if not feasible_layer:
                break

        if not feasible_layer:
            # Safe fallback: keep this layer's existing redundant rows and run
            # standard constrained active_replicas placement.
            fb_active, fb_valid = build_active_map(
                physical_to_logical_map[l_idx : l_idx + 1],
                tokens_per_expert[:, l_idx : l_idx + 1, :],
                layout,
                num_logical_experts,
                num_extra_replicas=effective_extra,
            )
            fb_active_np = fb_active.to("cpu").numpy()[0]
            w_copy = min(active_width, fb_active_np.shape[-1])
            active_out[l_idx, :, :w_copy] = fb_active_np[:, :w_copy]
            num_valid_out[l_idx] = (active_out[l_idx] >= 0).sum(-1)
            continue

        # Assign redundant rows per rank stickily and map active slots to physical ids.
        xq_slot_lookup: list[dict[int, int]] = [dict() for _ in range(ep_size)]
        for r_idx in range(ep_size):
            n_idx = r_idx // num_gpus_per_node
            g_idx = r_idx % num_gpus_per_node
            new_red_row = _assign_node_redundant_rows(
                rank_xq_experts[r_idx],
                current_red[l_idx, n_idx, g_idx],
                order,
                bg_layer,
                g_idx,
            )
            new_p2l_4d[l_idx, n_idx, g_idx, base_rows:] = new_red_row
            for red_slot, e_val in enumerate(new_red_row.tolist()):
                xq_slot_lookup[r_idx][e_val] = base_rows + red_slot

        for e_idx in range(num_logical_experts):
            ranks_e = sorted(assigned_ranks[e_idx])
            bg = int(bg_layer[e_idx])
            num_valid_out[l_idx, e_idx] = len(ranks_e)
            for rep_idx, r_idx in enumerate(ranks_e):
                if r_idx % num_gpus_per_node == bg:
                    local_slot = int(base_local_slot[l_idx, e_idx])
                else:
                    local_slot = xq_slot_lookup[r_idx][e_idx]
                active_out[l_idx, e_idx, rep_idx] = r_idx * rows_per_rank + local_slot

    new_p2l = torch.from_numpy(new_p2l_4d.reshape(num_layers, num_physical)).to(
        device=device, dtype=p2l_dtype
    )
    active_t = torch.from_numpy(active_out).to(device=device, dtype=torch.int32)
    num_valid_t = torch.from_numpy(num_valid_out).to(device=device, dtype=torch.int32)
    return new_p2l, active_t, num_valid_t


def _rank_load_balance(
    active_map: torch.Tensor, num_valid: torch.Tensor, tokens: torch.Tensor, layout: ActiveLayout
) -> float:
    """Rank load max/mean of ``tokens`` (``[layers, logical]``) over the active
    replicas, an expert's tokens split evenly over them; mean over layers."""
    num_layers = active_map.shape[0]
    valid = active_map >= 0
    ranks = torch.where(valid, active_map.long() // layout.rows_per_rank, 0)
    replica_load = (tokens / num_valid.clamp(min=1)).unsqueeze(-1).expand_as(ranks) * valid
    rank_load = torch.zeros((num_layers, layout.ep_size), device=active_map.device)
    rank_load.scatter_add_(1, ranks.flatten(1), replica_load.flatten(1))
    return float((rank_load.max(-1).values / rank_load.mean(-1).clamp(min=1e-6)).mean())


def describe_active_replicas(
    active_map: torch.Tensor,
    num_valid: torch.Tensor,
    tokens_per_expert: torch.Tensor,
    layout: ActiveLayout,
    previous: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
) -> str:
    """One log line: active experts per rank, extra replicas, and the rank load
    max/mean of the statistics window (summed over its steps, mean over layers),
    also under the ``previous`` (active map, num_valid) when given."""
    num_layers = active_map.shape[0]
    valid = active_map >= 0
    ranks = torch.where(valid, active_map.long() // layout.rows_per_rank, 0)
    per_rank = torch.zeros((num_layers, layout.ep_size), dtype=torch.int64, device=active_map.device)
    per_rank.scatter_add_(1, ranks.flatten(1), valid.flatten(1).long())
    tokens = tokens_per_expert.to(device=active_map.device, dtype=torch.float32).sum(0)
    balance = _rank_load_balance(active_map, num_valid, tokens, layout)
    extra = int(num_valid.sum()) - num_valid.numel()
    kernel = f"{layout.slots_per_rank} active slots" if layout.store else "all rows"
    before = (
        ""
        if previous is None
        else f" (before {_rank_load_balance(*previous, tokens, layout):.3f})"
    )
    return (
        f"experts/rank {int(per_rank.min())}-{int(per_rank.max())} "
        f"of {layout.rows_per_rank} rows (kernel: {kernel}), "
        f"extra replicas {extra / num_layers:.1f}/layer, "
        f"rank load max/mean {balance:.3f}{before}"
    )
