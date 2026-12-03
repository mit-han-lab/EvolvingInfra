# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: Apache-2.0
# Adapted from DeepInfer deepinfer/model_executor/eplb/shuffle.py@a679bb8 (Apache License 2.0):
# expert_model_parallel_shuffle_inplace_intranode and its planning helpers (_plan_intra_copies,
# _remote_routes, _paired_sender, _first_slot_per_expert), and the setup of its mirror
# (deepinfer/model_executor/eplb/__init__.py:195-220).
"""Move expert weights between the GPUs of one node, in place.

DeepInfer's in-node shuffle, per MoE layer: every rank copies the rows its peers
will read into a symmetric-memory mirror, all ranks wait, and every rank reads
the experts it lacks straight from a peer's mirror over NVLink. No NCCL is
involved, and nothing is allocated per call.

Changes from DeepInfer:

- The group is the GPUs of one node, never DeepInfer's NVLink domain, which on
  an NVL72 rack would span nodes and move weights across them.
- The mirror holds only the rows that peers read (and a rank's own sources of
  same-GPU copies), not every row of the layer. With redundant rows that is at
  most ``gpus * R`` rows, about 0.3 GB at R = 4 instead of a whole 2 GB layer.
- It is allocated and rendezvoused once at startup, before the KV pool is
  sized, so the first rewrite pays no allocation (DeepInfer's cold 4-9 s).

Without symmetric memory it falls back to NCCL point-to-point sends straight into
the destination rows, from rows that keep their expert (base rows never change).
"""

from __future__ import annotations

import logging
from typing import Dict, List, NamedTuple, Optional, Sequence, Tuple

import torch
import torch.distributed as dist

logger = logging.getLogger(__name__)


def _plan_intra_copies(
    origin_local: Sequence[int], current_local: Sequence[int]
) -> Tuple[List[bool], List[Tuple[int, int]]]:
    """The moves one GPU can do alone. ``received[dst]``: slot dst needs no remote
    data; ``copies``: (src, dst) pairs on this GPU, each dst from the first slot
    that held its expert (DeepInfer's pairing, in O(slots))."""
    received = [o == c for o, c in zip(origin_local, current_local)]
    first: Dict[int, int] = {}
    for slot, expert in enumerate(origin_local):
        first.setdefault(expert, slot)
    copies = []
    for dst, expert in enumerate(current_local):
        if not received[dst] and expert in first:
            received[dst] = True
            copies.append((first[expert], dst))
    return received, copies


def _remote_routes(
    origin: Sequence[int], current: Sequence[int], num_local: int, expert: int
) -> Tuple[List[Tuple[int, int]], List[int]]:
    """The ranks holding ``expert`` before, as (rank, first local slot) in rank
    order, and the ranks that need it and do not hold it, in rank order."""
    senders: List[Tuple[int, int]] = []
    for i, e in enumerate(origin):
        if e == expert and (not senders or senders[-1][0] != i // num_local):
            senders.append((i // num_local, i % num_local))
    wanters: List[int] = []
    for i, e in enumerate(current):
        if e == expert and (not wanters or wanters[-1] != i // num_local):
            wanters.append(i // num_local)
    sender_ranks = {rank for rank, _ in senders}
    receivers = [rank for rank in wanters if rank not in sender_ranks]
    return senders, receivers


def _paired_sender(j: int, num_senders: int, num_receivers: int) -> int:
    """Which sender serves the j-th receiver: the first n * num_senders receivers
    in runs of n per sender, the rest round-robin. Both sides use this function,
    so they agree."""
    n = num_receivers // num_senders
    return j // n if j < n * num_senders else j - n * num_senders


def _first_slot_per_expert(
    experts: Sequence[int], skip: Optional[Sequence[bool]] = None
) -> List[Tuple[int, int]]:
    """(expert, first slot) in expert order; slots with ``skip[i]`` set are left out."""
    first: Dict[int, int] = {}
    for i, expert in enumerate(experts):
        if skip is None or not skip[i]:
            first.setdefault(expert, i)
    return sorted(first.items())


class LayerPlan(NamedTuple):
    """One rank's part of a layer's shuffle (local slot ids)."""

    # (local source slot) per mirror row of this rank, in mirror order.
    mirror_sources: List[int]
    # (destination slot, this rank's mirror row): same-GPU copies whose source may change.
    intra: List[Tuple[int, int]]
    # (destination slot, sender rank, sender's mirror row).
    reads: List[Tuple[int, int, int]]
    # (destination slot, source slot) once reads are done: further slots of a received expert.
    fixups: List[Tuple[int, int]]
    # Largest mirror any rank of the node needs for this layer.
    max_mirror_rows: int


def plan_layer(
    origin: Sequence[int],
    current: Sequence[int],
    num_local: int,
    rank: int,
    num_ranks: int,
) -> LayerPlan:
    """The shuffle of one layer from ``origin`` to ``current`` (one node's slots,
    rank-major), as DeepInfer's in-node shuffle does it. Every rank computes the
    whole node's mirror layout the same way, so the mirror rows agree."""
    mirror_rows: List[Dict[int, int]] = [dict() for _ in range(num_ranks)]
    mirror_sources: List[List[int]] = [[] for _ in range(num_ranks)]

    def expose(owner: int, slot: int) -> int:
        rows = mirror_rows[owner]
        if slot not in rows:
            rows[slot] = len(mirror_sources[owner])
            mirror_sources[owner].append(slot)
        return rows[slot]

    intra: List[Tuple[int, int]] = []
    reads: List[Tuple[int, int, int]] = []
    fixups: List[Tuple[int, int]] = []
    for r in range(num_ranks):
        base = r * num_local
        origin_local = origin[base : base + num_local]
        current_local = current[base : base + num_local]
        received, copies = _plan_intra_copies(origin_local, current_local)
        for src, dst in copies:
            # The source slot may itself change in this layer: read it from the mirror.
            row = expose(r, src)
            if r == rank:
                intra.append((dst, row))
        received_slot: Dict[int, int] = {}
        for expert, dst in _first_slot_per_expert(current_local, skip=received):
            senders, receivers = _remote_routes(origin, current, num_local, expert)
            sender, slot = senders[
                _paired_sender(receivers.index(r), len(senders), len(receivers))
            ]
            row = expose(sender, slot)
            received_slot[expert] = dst
            if r == rank:
                reads.append((dst, sender, row))
        if r == rank:
            for i in range(num_local):
                if not received[i] and received_slot.get(current_local[i]) != i:
                    fixups.append((i, received_slot[current_local[i]]))
    return LayerPlan(
        mirror_sources=mirror_sources[rank],
        intra=intra,
        reads=reads,
        fixups=fixups,
        max_mirror_rows=max(len(s) for s in mirror_sources),
    )


class NodeShuffle:
    """In-place expert moves between the GPUs of one node (see module docstring).

    ``sample_weights``: the expert-major tensors of one MoE layer (every layer has
    the same shapes), e.g. ``model.routed_experts_weights_of_layer[l]``.
    ``mirror_rows``: rows of the mirror, the most any rank exposes in a layer.
    """

    def __init__(
        self,
        sample_weights: Sequence[torch.Tensor],
        *,
        group: dist.ProcessGroup,
        mirror_rows: int,
    ):
        self.group = group
        self.rank = dist.get_rank(group)
        self.num_ranks = dist.get_world_size(group)
        self.mirror_rows = mirror_rows
        self.mirrors: Optional[List[torch.Tensor]] = None
        self.peer_mirrors: Optional[List[List[torch.Tensor]]] = None
        try:
            import torch.distributed._symmetric_memory as symm_mem

            if hasattr(symm_mem, "enable_symm_mem_for_group"):
                symm_mem.enable_symm_mem_for_group(group.group_name)
            self.mirrors = [
                symm_mem.empty(
                    (mirror_rows, *w.shape[1:]), dtype=w.dtype, device=w.device
                )
                for w in sample_weights
            ]
            handles = [
                symm_mem.rendezvous(m, group.group_name) for m in self.mirrors
            ]
            self.peer_mirrors = [
                [
                    h.get_buffer(r, tuple(m.shape), m.dtype)
                    for m, h in zip(self.mirrors, handles)
                ]
                for r in range(self.num_ranks)
            ]
        except Exception as e:  # noqa: BLE001 - any failure means: no mirror
            logger.warning(
                "Expert shuffle: no symmetric-memory mirror (%s); moves use NCCL "
                "point-to-point sends instead.",
                e,
            )
            self.mirrors = self.peer_mirrors = None
        mirror_bytes = sum(m.numel() * m.element_size() for m in self.mirrors or [])
        logger.info(
            "Expert shuffle over %d GPUs of a node: %s mirror of %d rows (%.2f GB)",
            self.num_ranks,
            "symmetric-memory" if self.mirrors else "no",
            mirror_rows,
            mirror_bytes / 1e9,
        )
        # Warm the barrier (and the NCCL communicator behind it) once here, not in
        # the first rewrite.
        dist.barrier(group=self.group)

    @property
    def uses_mirror(self) -> bool:
        return self.mirrors is not None

    def shuffle(
        self,
        origin: torch.Tensor,
        current: torch.Tensor,
        weights_of_layer: Dict[int, List[torch.Tensor]],
        layer_ids: Sequence[int],
    ) -> int:
        """Move every layer of ``layer_ids`` from ``origin`` to ``current``
        (``[layers, node slots]`` CPU maps, rank-major). Every rank of the group
        calls it with the same maps. Returns the slots this rank rewrote."""
        rewritten = 0
        for layer_id in layer_ids:
            origin_row = origin[layer_id].tolist()
            current_row = current[layer_id].tolist()
            if origin_row == current_row:
                continue  # the same on every rank: nobody waits
            weights = weights_of_layer[layer_id]
            num_local = weights[0].shape[0]
            if self.uses_mirror:
                plan = plan_layer(
                    origin_row, current_row, num_local, self.rank, self.num_ranks
                )
                if plan.max_mirror_rows > self.mirror_rows:
                    raise RuntimeError(
                        f"Layer {layer_id} needs {plan.max_mirror_rows} mirror rows, "
                        f"the mirror holds {self.mirror_rows}"
                    )
                self._run_mirror(plan, weights)
                rewritten += len(plan.intra) + len(plan.reads) + len(plan.fixups)
            else:
                rewritten += self._run_p2p(origin_row, current_row, weights, num_local)
        return rewritten

    def _run_mirror(self, plan: LayerPlan, weights: Sequence[torch.Tensor]) -> None:
        mirror = self.mirrors
        dist.barrier(group=self.group)  # every rank has read the previous layer's mirrors
        for row, slot in enumerate(plan.mirror_sources):
            for m, w in zip(mirror, weights):
                m[row].copy_(w[slot])
        dist.barrier(group=self.group)  # every mirror is ready
        for dst, row in plan.intra:
            for w, m in zip(weights, mirror):
                w[dst].copy_(m[row])
        for dst, sender, row in plan.reads:
            for w, peer in zip(weights, self.peer_mirrors[sender]):
                w[dst].copy_(peer[row])
        for dst, src in plan.fixups:
            for w in weights:
                w[dst].copy_(w[src])

    def _run_p2p(
        self,
        origin: Sequence[int],
        current: Sequence[int],
        weights: Sequence[torch.Tensor],
        num_local: int,
    ) -> int:
        """NCCL fallback: every changed slot receives its expert straight from a
        slot that keeps its expert (a base row), so no source is overwritten in
        the same batch and no staging buffer is needed."""
        stable: Dict[int, List[int]] = {}  # expert -> global slots that keep it
        for slot, (o, c) in enumerate(zip(origin, current)):
            if o == c:
                stable.setdefault(o, []).append(slot)
        ops: List[dist.P2POp] = []
        local_copies: List[Tuple[int, int]] = []
        base = self.rank * num_local
        rewritten = 0
        for slot, (o, c) in enumerate(zip(origin, current)):
            if o == c:
                continue
            holders = stable.get(c)
            if not holders:
                raise RuntimeError(
                    f"No unchanged slot holds expert {c}; the point-to-point fallback "
                    "needs one (base rows never change)"
                )
            dst_rank, src_slot = slot // num_local, holders[0]
            src_rank = src_slot // num_local
            if dst_rank == self.rank and src_rank == self.rank:
                local_copies.append((slot - base, src_slot - base))
            elif dst_rank == self.rank:
                peer = dist.get_global_rank(self.group, src_rank)
                ops += [dist.P2POp(dist.irecv, w[slot - base], peer, self.group) for w in weights]
            elif src_rank == self.rank:
                peer = dist.get_global_rank(self.group, dst_rank)
                ops += [
                    dist.P2POp(dist.isend, w[src_slot - base], peer, self.group)
                    for w in weights
                ]
            if dst_rank == self.rank:
                rewritten += 1
        for dst, src in local_copies:
            for w in weights:
                w[dst].copy_(w[src])
        if ops:
            for req in dist.batch_isend_irecv(ops):
                req.wait()
        return rewritten
