# Adapted from SGLang python/sglang/srt/eplb/eplb_manager.py (commit 297e54fd10), modified for evolving-infra.
from __future__ import annotations

import logging
import time
from typing import TYPE_CHECKING, Any, Callable, List

import numpy as np
import torch
import torch.cuda
import torch.distributed as dist
from torch import nn

from decoupled_engine.srt.elastic_ep.elastic_ep import ElasticEPStateManager
from decoupled_engine.srt.environ import envs
from decoupled_engine.srt.eplb import redundant_rows
from decoupled_engine.srt.eplb.active_replicas import (
    bucket_steps,
    build_active_map,
    build_active_map_with_redundant_rows,
    describe_active_replicas,
    resolve_num_extra_experts,
)
from decoupled_engine.srt.eplb.expert_distribution import (
    get_draft_expert_distribution_recorder,
    get_global_expert_distribution_recorder,
)
from decoupled_engine.srt.eplb.expert_location import (
    ExpertLocationMetadata,
    format_expert_location_layout,
    format_expert_location_layout_diff,
    get_draft_expert_location_metadata,
    get_global_expert_location_metadata,
    num_extra_active_replicas,
    num_placement_units,
    num_redundant_rows_per_rank,
    ranks_per_node,
    rewrites_multi_node_redundant_rows,
    rewrites_redundant_rows,
)
from decoupled_engine.srt.eplb.expert_location_updater import ExpertLocationUpdater
from decoupled_engine.srt.eplb.node_shuffle import NodeShuffle
from decoupled_engine.srt.runtime_context import get_exec, get_model, get_parallel

if TYPE_CHECKING:
    from decoupled_engine.srt.configs.model_config import ModelConfig

logger = logging.getLogger(__name__)


def first_rebalance_num_iterations(interval: int, window) -> int:
    """Passes before the first rebalance with SGLANG_V41_EPLB_EARLY_FIRST_REBALANCE:
    interval // 4, as DeepSeek's reference engine (DeepInfer) does, then every
    interval. Never fewer passes than the statistics window, so the first rebalance
    sees a full window (window -1/None: unbounded or unset)."""
    first = interval // 4
    if window is not None and window > 0:
        first = max(first, window)
    return max(1, min(first, interval))


class EPLBManager:
    def __init__(
        self,
        *,
        model_config: ModelConfig,
        get_model: Callable[[], nn.Module],
        get_expert_location_updater: Callable[[], ExpertLocationUpdater],
        get_expert_backup_client: Callable[[], Any],
        get_weight_updater: Callable[[], Any],
    ):
        super().__init__()
        # These collaborators are set on ModelRunner AFTER EPLBManager is
        # constructed (model load, expert_backup_client, weight_updater), so
        # they are read through getters at rebalance time, not captured here.
        self._model_config = model_config
        self._get_model = get_model
        self._get_expert_location_updater = get_expert_location_updater
        self._get_expert_backup_client = get_expert_backup_client
        self._get_weight_updater = get_weight_updater
        self._rebalance_layers_per_chunk = (
            get_exec().moe.eplb_rebalance_layers_per_chunk
        )
        self._rebalance_num_iterations = get_exec().moe.eplb_rebalance_num_iterations
        self._early_first_rebalance_pending = (
            envs.SGLANG_V41_EPLB_EARLY_FIRST_REBALANCE.get()
        )
        self._rebalance_disabled_reason = None
        self._rebalance_disabled_logged = False
        # --ep-redundant-experts-mode runtime: the in-node shuffle (prepare_redundant_rows).
        self._node_shuffle: NodeShuffle | None = None

        # Otherwise, the circular buffer will contain stale data. If the case is needed, it can be implemented.
        assert (
            get_exec().moe.eplb_rebalance_num_iterations
            >= get_exec().moe.expert_distribution_recorder_buffer_size
        ), (
            "eplb_rebalance_num_iterations must be greater than expert_distribution_recorder_buffer_size"
        )

        if not get_global_expert_distribution_recorder().recording:
            get_global_expert_distribution_recorder().start_record()

        logger.info(
            f"[EPLBManager] system started, will rebalance per {self._rebalance_num_iterations} iterations"
            + (
                f" (first after {first_rebalance_num_iterations(self._rebalance_num_iterations, get_exec().moe.expert_distribution_recorder_buffer_size)})."
                if self._early_first_rebalance_pending
                else "."
            )
        )

        self._main_generator = self._entrypoint()

    def on_forward_pass_end(self):
        next(self._main_generator)

    def reset_generator(self):
        self._main_generator = self._entrypoint()

    def disable_rebalance(self, reason: str):
        self._rebalance_disabled_reason = reason
        self._rebalance_disabled_logged = False
        self.reset_generator()

    def enable_rebalance(self):
        self._rebalance_disabled_reason = None
        self._rebalance_disabled_logged = False
        self.reset_generator()

    # can be more complex if needed
    def _entrypoint(self):
        num_iterations = self._rebalance_num_iterations
        if self._early_first_rebalance_pending:
            # Only the engine's first rebalance; a generator reset keeps the interval.
            self._early_first_rebalance_pending = False
            num_iterations = first_rebalance_num_iterations(
                self._rebalance_num_iterations,
                get_exec().moe.expert_distribution_recorder_buffer_size,
            )
        while True:
            for _ in range(num_iterations):
                yield
            num_iterations = self._rebalance_num_iterations

            yield from self.rebalance()

    def rebalance(self):
        if self._rebalance_disabled_reason is not None:
            if not self._rebalance_disabled_logged:
                logger.debug(
                    "[EPLBManager] rebalance disabled: %s",
                    self._rebalance_disabled_reason,
                )
                self._rebalance_disabled_logged = True
            return

        elastic_state = ElasticEPStateManager.instance()
        is_post_scale_rebalance = elastic_state is not None and elastic_state.has_scaled
        # A failed later scale leaves the previously committed world serving.
        if is_post_scale_rebalance and (
            elastic_state.pending_ep_size is not None
            or elastic_state.scale_phase not in ("serving_expanded", "failed")
        ):
            return

        logger.info("[EPLBManager] rebalance start")

        enable_timing = self._rebalance_layers_per_chunk is None

        if enable_timing:
            torch.get_device_module().synchronize()
            time_start = time.time()

        dump_record_output = get_global_expert_distribution_recorder().dump_record(
            output_mode="object"
        )
        logical_count = dump_record_output["logical_count"]
        average_utilization_rate_over_window = dump_record_output[
            "average_utilization_rate_over_window"
        ]

        # Check whether rebalancing is needed
        if not self._check_rebalance_needed(average_utilization_rate_over_window):
            return

        if get_exec().moe.ep_dispatch_algorithm == "active":
            if rewrites_redundant_rows():
                self._rewrite_redundant_rows(logical_count)
                msg = "[EPLBManager] rebalance end (redundant rows rewritten)"
            elif rewrites_multi_node_redundant_rows():
                self._rewrite_multi_node_redundant_rows_and_active(logical_count)
                msg = "[EPLBManager] rebalance end (multi-node redundant rows + active replicas)"
            else:
                self._switch_active_replicas(logical_count)
                msg = "[EPLBManager] rebalance end (active replicas switched)"
            self._switch_draft_active_replicas()
            if enable_timing:
                torch.get_device_module().synchronize()
                msg += f" time={time.time() - time_start:.3f}s"
            logger.info(msg)
            return

        expert_location_metadata = self._compute_expert_location_metadata(
            logical_count,
            broadcast_over_world=is_post_scale_rebalance,
        )

        from decoupled_engine.srt.model_executor.model_runner_components.moe_ep_setup import (
            init_lplb_solvers,
        )

        update_layer_ids_chunks = self._compute_update_layer_ids_chunks()
        all_update_layer_ids = [
            layer_id for chunk in update_layer_ids_chunks for layer_id in chunk
        ]
        self._log_rebalance_layout_before_update(
            expert_location_metadata,
            update_layer_ids=all_update_layer_ids,
        )
        for chunk_layer_ids in update_layer_ids_chunks:
            if len(update_layer_ids_chunks) > 1:
                yield
            update_expert_location_with_recovery(
                expert_location_updater=self._get_expert_location_updater(),
                model=self._get_model(),
                new_expert_location_metadata=expert_location_metadata,
                update_layer_ids=chunk_layer_ids,
                tp_rank=(
                    self._elastic_global_rank()
                    if is_post_scale_rebalance
                    else get_parallel().tp_rank
                ),
                use_flat_topology=is_post_scale_rebalance,
                expert_backup_client=self._get_expert_backup_client(),
                update_weights_from_disk_callable=self._get_weight_updater().update_weights_from_disk,
                ep_dispatch_algorithm=get_exec().moe.ep_dispatch_algorithm,
                init_lplb_solvers_callable=lambda: init_lplb_solvers(
                    model_config=self._model_config
                ),
            )
            if is_post_scale_rebalance:
                # P2P waits only synchronize participating peers. Ranks without
                # moves must also install this chunk before NIXL resumes.
                dist.barrier()

        self._log_rebalance_layout_after_update(update_layer_ids=all_update_layer_ids)

        msg = f"[EPLBManager] rebalance end"
        if enable_timing:
            torch.get_device_module().synchronize()
            time_end = time.time()
            msg += f" time={time_end - time_start:.3f}s"
        logger.info(msg)

    def prepare_redundant_rows(self, model: nn.Module) -> None:
        """Set up the in-node shuffle of ``--ep-redundant-experts-mode runtime``
        once the weights are loaded and before the KV pool is sized, so the first
        rewrite allocates nothing. Every rank of the engine calls it."""
        single_node = rewrites_redundant_rows()
        multi_node = rewrites_multi_node_redundant_rows()
        if (not single_node and not multi_node) or self._node_shuffle is not None:
            return
        world = dist.group.WORLD
        if dist.get_world_size(world) != get_parallel().ep_size or (
            dist.get_rank(world) != get_parallel().moe_ep_rank
        ):
            raise ValueError(
                "Runtime redundant rows require WORLD ranks to match the engine's "
                "EP ranks"
            )
        if single_node:
            shuffle_group = world
        else:
            gpus = ranks_per_node()
            nnodes = num_placement_units()
            if gpus < 2 or gpus * nnodes != get_parallel().ep_size:
                raise ValueError(
                    f"Multi-node redundant rows require ep_size={get_parallel().ep_size} "
                    f"== nnodes({nnodes}) * ranks_per_node({gpus}) with ranks_per_node >= 2"
                )
            my_node = dist.get_rank(world) // gpus
            shuffle_group = None
            for node_idx in range(nnodes):
                ranks = list(range(node_idx * gpus, (node_idx + 1) * gpus))
                grp = dist.new_group(ranks=ranks)
                if node_idx == my_node:
                    shuffle_group = grp
        weights_of_layer = model.routed_experts_weights_of_layer
        self._node_shuffle = NodeShuffle(
            weights_of_layer[min(weights_of_layer)],
            group=shuffle_group,
            # A GPU exposes at most the R rows each GPU of the node rewrites.
            mirror_rows=ranks_per_node() * num_redundant_rows_per_rank(),
        )

    def _rewrite_redundant_rows(self, logical_count: torch.Tensor) -> None:
        """Choose the redundant rows from the window's per-step counts
        (``[steps, layers, logical]``, summed over ranks): rank 0 plans on the CPU,
        every rank copies its changed rows from their base rows inside the node,
        then installs the new placement in place. The base rows never change."""
        metadata = get_global_expert_location_metadata()
        gpus, num_redundant = ranks_per_node(), num_redundant_rows_per_rank()
        origin = metadata.physical_to_logical_map_cpu.clone()
        base, rows = redundant_rows.split_node_map(origin.numpy(), gpus, num_redundant)
        start = time.perf_counter()
        planned = torch.empty(
            rows.shape, dtype=torch.int32, device=metadata.physical_to_logical_map.device
        )
        if dist.get_rank() == 0:
            counts = bucket_steps(logical_count).to("cpu", torch.float64).numpy()
            base_gpu = redundant_rows.base_gpu_of(base, metadata.num_logical_experts)
            planned.copy_(
                torch.from_numpy(
                    redundant_rows.plan_redundant_rows(counts, base_gpu, rows)
                )
            )
        dist.broadcast(planned, src=0)
        current = torch.from_numpy(
            redundant_rows.compose_node_map(base, planned.cpu().numpy().astype(np.int64))
        )
        plan_secs = time.perf_counter() - start

        if self._node_shuffle is None:
            logger.warning(
                "[EPLBManager] the redundant-row shuffle was not prepared at startup; "
                "allocating its mirror now"
            )
            self.prepare_redundant_rows(self._get_model())
        model = self._get_model()
        rewritten = self._node_shuffle.shuffle(
            origin,
            current,
            model.routed_experts_weights_of_layer,
            sorted(model.routed_experts_weights_of_layer.keys()),
        )
        torch.get_device_module(metadata.physical_to_logical_map.device).synchronize()
        shuffle_secs = time.perf_counter() - start - plan_secs
        metadata.set_redundant_rows(current)
        install_secs = time.perf_counter() - start - plan_secs - shuffle_secs
        if dist.get_rank() == 0:
            logger.info(
                "[EPLBManager] redundant rows: %d of %d changed; window GPU load "
                "max/mean %.4f -> %.4f; plan %.3fs, shuffle %.3fs, install %.3fs",
                int((current != origin).sum()),
                rows.size,
                _gpu_load_balance(counts, origin.numpy(), gpus),
                _gpu_load_balance(counts, current.numpy(), gpus),
                plan_secs,
                shuffle_secs,
                install_secs,
            )
        elif rewritten:
            logger.debug("[EPLBManager] %d rows rewritten on this rank", rewritten)

    def _switch_active_replicas(self, logical_count: torch.Tensor) -> None:
        metadata = get_global_expert_location_metadata()
        _install_active_replicas(
            metadata,
            logical_count,
            num_extra_active_replicas(metadata.ep_size),
            label="active replicas",
        )

    def _rewrite_multi_node_redundant_rows_and_active(
        self, logical_count: torch.Tensor
    ) -> None:
        """Jointly rewrite each node's intra-node redundant rows over NVLink
        and install the resulting EP-wide active replicas in place.

        Base rows on every node never move (100% node-scope weight placement
        and zero-move P/D switching preserved); each node shuffles only its own
        R redundant rows per GPU in parallel over its intra-node group.
        """
        from decoupled_engine.srt.layers.moe.mega_moe import (
            refresh_mega_moe_active_slots,
        )

        metadata = get_global_expert_location_metadata()
        gpus = ranks_per_node()
        num_redundant = num_redundant_rows_per_rank()
        rows_per_rank = metadata.active_layout.rows_per_rank
        origin_cpu = metadata.physical_to_logical_map_cpu.clone()
        device = metadata.physical_to_logical_map.device
        active_map = torch.empty_like(metadata.logical_to_active_physical_map)
        num_valid = torch.empty_like(metadata.logical_to_active_physical_map_num_valid)
        new_p2l_dev = torch.empty_like(metadata.physical_to_logical_map)

        start = time.perf_counter()
        if dist.get_rank() == 0:
            counts = bucket_steps(logical_count)
            planned_p2l, planned_active, planned_valid = (
                build_active_map_with_redundant_rows(
                    origin_cpu,
                    counts,
                    metadata.active_layout,
                    metadata.num_logical_experts,
                    num_extra_replicas=num_extra_active_replicas(metadata.ep_size),
                    num_gpus_per_node=gpus,
                    num_redundant_per_rank=num_redundant,
                    active_width=active_map.shape[-1],
                )
            )
            new_p2l_dev.copy_(planned_p2l.to(device=device, dtype=new_p2l_dev.dtype))
            active_map.copy_(planned_active.to(device=active_map.device))
            num_valid.copy_(planned_valid.to(device=num_valid.device))
            previous = (
                metadata.logical_to_active_physical_map.clone(),
                metadata.logical_to_active_physical_map_num_valid.clone(),
            )
        dist.broadcast(new_p2l_dev, src=0)
        dist.broadcast(active_map, src=0)
        dist.broadcast(num_valid, src=0)
        new_p2l_cpu = new_p2l_dev.to("cpu", origin_cpu.dtype)
        plan_secs = time.perf_counter() - start

        if self._node_shuffle is None:
            logger.warning(
                "[EPLBManager] multi-node redundant-row shuffle was not prepared at "
                "startup; allocating its mirror now"
            )
            self.prepare_redundant_rows(self._get_model())
        my_node = dist.get_rank() // gpus
        node_slots = gpus * rows_per_rank
        node_start = my_node * node_slots
        node_end = node_start + node_slots
        model = self._get_model()
        rewritten = self._node_shuffle.shuffle(
            origin_cpu[:, node_start:node_end],
            new_p2l_cpu[:, node_start:node_end],
            model.routed_experts_weights_of_layer,
            sorted(model.routed_experts_weights_of_layer.keys()),
        )
        torch.get_device_module(device).synchronize()
        shuffle_secs = time.perf_counter() - start - plan_secs

        metadata.set_redundant_rows(
            new_p2l_cpu, active_replicas=(active_map, num_valid)
        )
        if metadata.active_layout.store:
            refresh_mega_moe_active_slots(metadata)
        install_secs = time.perf_counter() - start - plan_secs - shuffle_secs

        if dist.get_rank() == 0:
            total_red_slots = (
                origin_cpu.shape[0] * metadata.ep_size * num_redundant
            )
            changed = int((new_p2l_cpu != origin_cpu).sum())
            logger.info(
                "[EPLBManager] multi-node active+redundant: %d of %d redundant rows "
                "changed; %s; plan %.3fs, shuffle %.3fs, install %.3fs",
                changed,
                total_red_slots,
                describe_active_replicas(
                    active_map,
                    num_valid,
                    counts,
                    metadata.active_layout,
                    previous=previous,
                ),
                plan_secs,
                shuffle_secs,
                install_secs,
            )
        elif rewritten:
            logger.debug("[EPLBManager] %d rows rewritten on this rank", rewritten)

    def _switch_draft_active_replicas(self) -> None:
        """The draft MoE is a balancer group of its own, as DeepSeek's reference
        engine groups its MoE layers by layout
        (deepinfer/model_executor/models/deepseek.py@a679bb8): its active replicas
        come from the draft's own statistics window, with as many extra replicas
        as fill every rank's active slots (resolve_num_extra_experts). The target's
        are untouched. A window with no counts keeps the current set."""
        metadata = get_draft_expert_location_metadata()
        recorder = get_draft_expert_distribution_recorder()
        if metadata is None or not recorder.recording:
            return
        logical_count = recorder.dump_record(output_mode="object")["logical_count"]
        if not bool(logical_count.any()):
            logger.info("[EPLBManager] draft active set kept: no draft counts")
            return
        _install_active_replicas(
            metadata,
            logical_count,
            resolve_num_extra_experts(
                metadata.num_logical_experts,
                num_extra_active_replicas(metadata.ep_size),
                metadata.ep_size,
            ),
            label="draft active set",
        )

    def _compute_expert_location_metadata(
        self, logical_count, *, broadcast_over_world: bool
    ) -> ExpertLocationMetadata:
        if not broadcast_over_world:
            return ExpertLocationMetadata.init_by_eplb(
                self._model_config,
                logical_count,
            )

        current_metadata = get_global_expert_location_metadata()
        assert current_metadata is not None
        # One owner prevents process-local launch topology from influencing
        # the mapping chosen for the expanded world.
        if dist.get_rank() == 0:
            computed_metadata = ExpertLocationMetadata.init_by_eplb(
                self._model_config,
                logical_count,
                # Arbitrary append topologies may not preserve node divisibility.
                use_flat_topology=True,
            )
            physical_to_logical_map = (
                computed_metadata.physical_to_logical_map.contiguous()
            )
        else:
            physical_to_logical_map = torch.empty_like(
                current_metadata.physical_to_logical_map
            )

        dist.broadcast(physical_to_logical_map, src=0)
        return ExpertLocationMetadata.init_by_mapping(
            self._model_config,
            physical_to_logical_map,
            moe_ep_rank=self._elastic_global_rank(),
        )

    def _elastic_global_rank(self) -> int:
        return get_parallel().tp_rank + get_parallel().ep_join_rank_offset

    def _check_rebalance_needed(self, average_utilization_rate_over_window):
        if average_utilization_rate_over_window is None:
            return True

        if (
            average_utilization_rate_over_window
            > get_exec().moe.eplb_min_rebalancing_utilization_threshold
        ):
            logger.info(
                f"[EPLBManager] Skipped ep rebalancing: current GPU utilization {average_utilization_rate_over_window:.2f} > minimum rebalance threshold {get_exec().moe.eplb_min_rebalancing_utilization_threshold:.2f}"
            )
            return False

        return True

    def _compute_update_layer_ids_chunks(self) -> List[List[int]]:
        all_layer_ids = sorted(
            list(self._get_model().routed_experts_weights_of_layer.keys())
        )
        chunk_size = self._rebalance_layers_per_chunk or 1000000
        return list(_chunk_list(all_layer_ids, chunk_size=chunk_size))

    def _should_log_expert_location_metadata(self) -> bool:
        return (
            get_parallel().tp_rank == 0
            and envs.SGLANG_LOG_EXPERT_LOCATION_METADATA.get()
        )

    def _log_rebalance_layout_before_update(
        self,
        new_expert_location_metadata: ExpertLocationMetadata,
        update_layer_ids: List[int],
    ):
        if not self._should_log_expert_location_metadata():
            return

        old_expert_location_metadata = get_global_expert_location_metadata()
        logger.info(
            "[EPLBManager] rebalance layout before:\n%s",
            format_expert_location_layout(
                old_expert_location_metadata,
                layer_ids=update_layer_ids,
            ),
        )
        logger.info(
            "[EPLBManager] rebalance layout target:\n%s",
            format_expert_location_layout(
                new_expert_location_metadata,
                layer_ids=update_layer_ids,
            ),
        )
        logger.info(
            "[EPLBManager] rebalance layout diff:\n%s",
            format_expert_location_layout_diff(
                old_expert_location_metadata,
                new_expert_location_metadata,
                layer_ids=update_layer_ids,
            ),
        )

    def _log_rebalance_layout_after_update(self, update_layer_ids: List[int]):
        if not self._should_log_expert_location_metadata():
            return

        logger.info(
            "[EPLBManager] rebalance layout after:\n%s",
            format_expert_location_layout(
                get_global_expert_location_metadata(),
                layer_ids=update_layer_ids,
            ),
        )


def _install_active_replicas(
    metadata: ExpertLocationMetadata,
    logical_count: torch.Tensor,
    num_extra_replicas: int,
    *,
    label: str,
) -> None:
    """Choose the active replicas from the window's per-step counts
    (``[steps, layers, logical]``, summed over ranks) and install them in
    place. Rank 0 computes, every rank installs its broadcast, so all ranks
    dispatch alike. No weight moves; with the Mega MoE active-slot store each
    rank copies its new active rows into the slots on its own GPU."""
    from decoupled_engine.srt.layers.moe.mega_moe import (
        refresh_mega_moe_active_slots,
    )

    active_map = torch.empty_like(metadata.logical_to_active_physical_map)
    num_valid = torch.empty_like(metadata.logical_to_active_physical_map_num_valid)
    if dist.get_rank() == 0:
        # On the CPU (build_active_map): steps summed on the device first.
        build_start = time.time()
        counts = bucket_steps(logical_count)
        new_map, new_num_valid = build_active_map(
            metadata.physical_to_logical_map_cpu,
            counts,
            metadata.active_layout,
            metadata.num_logical_experts,
            num_extra_replicas=num_extra_replicas,
        )
        active_map.copy_(new_map)
        num_valid.copy_(new_num_valid)
        build_secs = time.time() - build_start
        previous = (
            metadata.logical_to_active_physical_map.clone(),
            metadata.logical_to_active_physical_map_num_valid.clone(),
        )
    dist.broadcast(active_map, src=0)
    dist.broadcast(num_valid, src=0)
    metadata.set_active_replicas(active_map, num_valid)
    if metadata.active_layout.store:
        # Copies this group's stores only: a draft switch does not copy the
        # target's again, nor a target switch the draft's.
        refresh_mega_moe_active_slots(metadata)
    if dist.get_rank() == 0:
        logger.info(
            "[EPLBManager] %s: %s, built in %.3fs",
            label,
            describe_active_replicas(
                active_map,
                num_valid,
                counts,
                metadata.active_layout,
                previous=previous,
            ),
            build_secs,
        )


def update_expert_location_with_recovery(
    *,
    expert_location_updater: ExpertLocationUpdater,
    model: nn.Module,
    new_expert_location_metadata: ExpertLocationMetadata,
    update_layer_ids: List[int],
    tp_rank: int,
    use_flat_topology: bool = False,
    expert_backup_client,
    update_weights_from_disk_callable,
    ep_dispatch_algorithm: str,
    init_lplb_solvers_callable,
):
    p2p_missing_logical_experts = expert_location_updater.update(
        model.routed_experts_weights_of_layer,
        new_expert_location_metadata,
        update_layer_ids=update_layer_ids,
        nnodes=get_parallel().nnodes,
        rank=tp_rank,
        use_flat_topology=use_flat_topology,
    )

    if len(p2p_missing_logical_experts) > 0:
        # Load the missing expert weights from disk
        if callable(getattr(model, "generate_weight_name_filter", None)):
            # Filter and load only missing expert weights
            weight_name_filter = model.generate_weight_name_filter(
                p2p_missing_logical_experts
            )
        else:
            # Do a full reload from disk/DRAM
            logger.info(
                "[Elastic EP] Model does not implement generate_weight_name_filter. "
                "Performing full weight reload."
            )
            weight_name_filter = None

        if expert_backup_client is not None and expert_backup_client.use_backup:
            # Load the missing weights from the DRAM backup
            expert_backup_client.update_weights(weight_name_filter)
        else:
            # Load the missing weights from disk
            update_weights_from_disk_callable(
                get_model().model_path,
                get_model().load_format,
                weight_name_filter=weight_name_filter,
            )

    # Re-init LPLB solvers after expert location update
    if ep_dispatch_algorithm == "lp":
        init_lplb_solvers_callable()


def _gpu_load_balance(counts: np.ndarray, node_map: np.ndarray, gpus: int) -> float:
    """DeepInfer's balance measure over ``counts`` (``[buckets, layers, logical]``):
    the per-bucket maximum GPU load over the mean, summed over buckets and layers;
    an expert's tokens split evenly over its replicas."""
    fractions = redundant_rows.replica_fractions(node_map, counts.shape[-1], gpus)
    loads = np.einsum("ble,leg->blg", counts, fractions)
    return float(loads.max(-1).sum() / max(loads.mean(-1).sum(), 1e-9))


def _chunk_list(items: List, chunk_size):
    for start_index in range(0, len(items), chunk_size):
        yield items[start_index : start_index + chunk_size]
