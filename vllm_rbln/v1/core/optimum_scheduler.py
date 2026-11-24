# Copyright 2025 Rebellions Inc. All rights reserved.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at:

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import json
import os
import time
from collections import defaultdict
from dataclasses import dataclass, field

import torch
from vllm.config import VllmConfig
from vllm.distributed.ec_transfer.ec_connector.base import (
    ECConnectorMetadata,
    ECConnectorRole,
)
from vllm.distributed.ec_transfer.ec_connector.factory import ECConnectorFactory
from vllm.distributed.kv_events import EventPublisherFactory
from vllm.multimodal import MULTIMODAL_REGISTRY, MultiModalRegistry
from vllm.v1.core.encoder_cache_manager import (
    EncoderCacheManager,
    EncoderDecoderCacheManager,
)
from vllm.v1.core.kv_cache_manager import KVCacheBlocks
from vllm.v1.core.kv_cache_metrics import KVCacheMetricsCollector
from vllm.v1.core.sched.interface import PauseState
from vllm.v1.core.sched.output import NewRequestData, SchedulerOutput
from vllm.v1.core.sched.request_queue import SchedulingPolicy, create_request_queue
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.engine import EngineCoreEventType
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.metrics.perf import ModelMetrics
from vllm.v1.metrics.stats import PrefixCacheStats
from vllm.v1.request import Request, RequestStatus
from vllm.v1.structured_output import StructuredOutputManager
from vllm.v1.utils import record_function_or_nullcontext

from vllm_rbln import prefill_resume
from vllm_rbln.logger import init_logger
from vllm_rbln.v1.core.optimum_kv_cache_manager import RBLNKVCacheManager

logger = init_logger(__name__)


@dataclass
class RBLNSchedulerOutput(SchedulerOutput):
    """
    block_table_dict: dict[str, torch.Tensor]
        Mapping from request ID to outer block table tensor
        for both prefill and decode.
    cached_block_table: list[int]
        List of cached outer block table entries for prefill.
    cached_length: list[int]
        List of cached lengths for each outer block for prefill.
    dummy_block: int
        The index of dummy block for padding. It is required
        if the number of requests is less than the number of batch_size
        in decode phase.
    """

    block_table_dict: dict[str, torch.Tensor] = field(default_factory=dict)
    cached_block_table: list[int] = field(default_factory=list)
    cached_length: list[int] = field(default_factory=list)
    dummy_block: int | None = None


class RBLNOptimumScheduler(Scheduler):
    def __init__(
        self,
        vllm_config: VllmConfig,
        kv_cache_config: KVCacheConfig,
        structured_output_manager: StructuredOutputManager,
        block_size: int,
        hash_block_size: int | None = None,
        mm_registry: MultiModalRegistry = MULTIMODAL_REGISTRY,
        include_finished_set: bool = False,
        log_stats: bool = False,
    ) -> None:
        self.vllm_config = vllm_config
        self.scheduler_config = vllm_config.scheduler_config
        self.cache_config = vllm_config.cache_config
        self.lora_config = vllm_config.lora_config
        self.kv_cache_config = kv_cache_config
        self.kv_events_config = vllm_config.kv_events_config
        self.parallel_config = vllm_config.parallel_config
        self.log_stats = log_stats
        self.observability_config = vllm_config.observability_config
        self.kv_metrics_collector: KVCacheMetricsCollector | None = None
        if self.observability_config.kv_cache_metrics:
            self.kv_metrics_collector = KVCacheMetricsCollector(
                self.observability_config.kv_cache_metrics_sample,
            )
        self.structured_output_manager = structured_output_manager
        self.is_encoder_decoder = vllm_config.model_config.is_encoder_decoder

        # include_finished_set controls whether a separate set of finished
        # request ids should be included in the EngineCoreOutputs returned
        # by update_from_outputs(). This is currently used in the multi-engine
        # case to track request lifetimes efficiently.
        self.finished_req_ids_dict: dict[int, set[str]] | None = (
            defaultdict(set) if include_finished_set else None
        )
        self.prev_step_scheduled_req_ids: set[str] = set()

        # Scheduling constraints.
        self.max_num_running_reqs = self.scheduler_config.max_num_seqs
        # Chunk-resumable prefill: admitted requests with prefill chunks left,
        # and the number of prefill steps since the last decode step.
        self._resume_pool: list[Request] = []
        if prefill_resume.ENABLED and self.cache_config.enable_prefix_caching:
            # Cached prefixes would let the scheduler's token count and the
            # chunk generator disagree, and could expose uncomputed KV blocks.
            raise ValueError("chunk-resumable prefill (VLLM_RBLN_PREFILL_RESUME_K>0) "
                             "requires --no-enable-prefix-caching")
        if prefill_resume.ENABLED and self.scheduler_config.policy != "fcfs":
            # A priority heap reorders the head the chunk scheduler picked.
            raise ValueError("chunk-resumable prefill (VLLM_RBLN_PREFILL_RESUME_K>0) "
                             "requires --scheduling-policy fcfs")
        self._resume_streak = 0
        self._pace_holds = 0
        self._resume_t0 = 0.
        self._pace: dict[str, tuple[int, float]] = {}  # request id -> (tokens seen, reader runs dry at)
        # [experiments] admission cap, re-read from VLLM_RBLN_ADMIT_CAP_FILE
        # whenever the engine is idle (default: max_num_seqs).
        self._admit_cap = self.max_num_running_reqs
        self.max_num_scheduled_tokens = (
            self.scheduler_config.max_num_scheduled_tokens
            if self.scheduler_config.max_num_scheduled_tokens
            else self.scheduler_config.max_num_batched_tokens
        )
        self.max_model_len = vllm_config.model_config.max_model_len
        self.enable_kv_cache_events = (
            self.kv_events_config is not None
            and self.kv_events_config.enable_kv_cache_events
        )
        # Create KVConnector for the Scheduler. Note that each Worker
        # will have a corresponding KVConnector with Role=WORKER.
        # KV Connector pushes/pull of remote KVs for P/D and offloading.
        self.connector = None
        self.connector_prefix_cache_stats: PrefixCacheStats | None = None
        self.recompute_kv_load_failures = True
        self.kv_event_publisher = EventPublisherFactory.create(
            self.kv_events_config,
            self.parallel_config.data_parallel_rank,
        )
        self.ec_connector = None
        if self.vllm_config.ec_transfer_config is not None:
            self.ec_connector = ECConnectorFactory.create_connector(
                config=self.vllm_config, role=ECConnectorRole.SCHEDULER
            )

        self._pending_free_mm_hashes: list[str] = []

        num_gpu_blocks = self.cache_config.num_gpu_blocks
        assert num_gpu_blocks is not None and num_gpu_blocks > 0

        self.block_size = self.cache_config.block_size
        # req_id -> Request
        self.requests: dict[str, Request] = {}
        # Scheduling policy
        try:
            self.policy = SchedulingPolicy(self.scheduler_config.policy)
        except ValueError as e:
            raise ValueError(
                f"Unknown scheduling policy: {self.scheduler_config.policy}"
            ) from e
        # Priority queues for requests.
        self.waiting = create_request_queue(self.policy)
        # requests skipped in waiting flow due async deps or constraints.
        self.skipped_waiting = create_request_queue(self.policy)
        self.running: list[Request] = []

        # The request IDs that are finished in between the previous and the
        # current steps. This is used to notify the workers about the finished
        # requests so that they can free the cached states for those requests.
        # This is flushed at the end of each scheduling step.
        self.finished_req_ids: set[str] = set()

        # Counter for requests waiting for streaming input. Used to calculate
        # number of unfinished requests
        self.num_waiting_for_streaming_input: int = 0

        # KV Connector: requests in process of async KV loading or recving
        self.finished_recving_kv_req_ids: set[str] = set()
        self.failed_recving_kv_req_ids: set[str] = set()

        # Create the KV cache manager.
        if (
            self.vllm_config.additional_config is not None
            and "attn_block_size" in self.vllm_config.additional_config
        ):
            attn_block_size = self.vllm_config.additional_config["attn_block_size"]
        else:
            attn_block_size = None
        # gemma3/gemma4: optimum-rbln's chunked prefill touches extra KV-cache
        # slots beyond the prompt (partition-alignment + trailing chunk
        # write-extent), so `allocate_slots` must reserve them. `prefill_chunk_size`
        # is persisted into `additional_config` during `sync_vllm_and_optimum`.
        archs = getattr(vllm_config.model_config.hf_config, "architectures", None) or []
        needs_chunked_prefill_pad = any("Gemma3" in a or "Gemma4" in a for a in archs)
        prefill_chunk_size = None
        image_prefill_chunk_size = None
        if needs_chunked_prefill_pad and vllm_config.additional_config is not None:
            prefill_chunk_size = vllm_config.additional_config.get("prefill_chunk_size")
            image_prefill_chunk_size = vllm_config.additional_config.get(
                "image_prefill_chunk_size"
            )

        # Create the KV cache manager.
        if hash_block_size is None:
            hash_block_size = block_size
        self.kv_cache_manager = RBLNKVCacheManager(
            kv_cache_config=kv_cache_config,
            max_model_len=self.max_model_len,
            max_num_batched_tokens=self.scheduler_config.max_num_batched_tokens,
            enable_caching=self.cache_config.enable_prefix_caching,
            use_eagle=False,
            log_stats=self.log_stats,
            enable_kv_cache_events=False,
            dcp_world_size=1,
            pcp_world_size=1,
            hash_block_size=hash_block_size,
            metrics_collector=self.kv_metrics_collector,
            attn_block_size=attn_block_size,
            max_num_seqs=self.max_num_running_reqs,
            is_encoder_decoder=self.is_encoder_decoder,
            prefill_chunk_size=prefill_chunk_size,
            image_prefill_chunk_size=image_prefill_chunk_size,
            needs_chunked_prefill_pad=needs_chunked_prefill_pad,
        )
        self.perf_metrics: ModelMetrics | None = None
        if self.log_stats and vllm_config.observability_config.enable_mfu_metrics:
            self.perf_metrics = ModelMetrics(vllm_config)

        # NOTE(vllm 0.22): inherited _update_after_schedule/update_from_output
        # read this attribute. Always False on RBLN (no routed-experts return).
        if vllm_config.model_config.enable_return_routed_experts:
            raise NotImplementedError("enable_return_routed_experts is not supported.")

        self.enable_return_routed_experts = False
        # Encoder-related.
        # It is not used in RBLN.
        # But for reuse original functions(e.g. free_request) in vLLM,
        # we keep it here.
        encoder_compute_budget = 0
        encoder_cache_size = 0

        # NOTE(woosuk): Here, "encoder" includes the vision encoder (and
        # projector if needed) for MM models as well as encoder-decoder
        # transformers.
        self.max_num_encoder_input_tokens = encoder_compute_budget
        # NOTE: For the models without encoder (e.g., text-only models),
        # the encoder cache will not be initialized because cache size is 0
        # for these models.
        self.encoder_cache_manager = (
            EncoderDecoderCacheManager(cache_size=encoder_cache_size)
            if self.is_encoder_decoder
            else EncoderCacheManager(cache_size=encoder_cache_size)
        )

        self.use_pp = False
        self.use_v2_model_runner = False
        self._pause_state: PauseState = PauseState.UNPAUSED

    def schedule(self) -> RBLNSchedulerOutput:
        # NOTE(woosuk) on the scheduling algorithm:
        # There's no "decoding phase" nor "prefill phase" in the scheduler.
        # Each request just has the num_computed_tokens and
        # num_tokens_with_spec. num_tokens_with_spec =
        # len(prompt_token_ids) + len(output_token_ids) + len(spec_token_ids).
        # At each step, the scheduler tries to assign tokens to the requests
        # so that each request's num_computed_tokens can catch up its
        # num_tokens_with_spec. This is general enough to cover
        # chunked prefills, prefix caching, speculative decoding,
        # and the "jump decoding" optimization in the future.

        scheduled_new_reqs: list[Request] = []
        scheduled_resumed_reqs: list[Request] = []
        scheduled_running_reqs: list[Request] = []
        preempted_reqs: list[Request] = []

        # req_to_new_block_ids: dict[str, tuple[list[int], ...]] = {}
        req_to_new_blocks: dict[str, KVCacheBlocks] = {}
        num_scheduled_tokens: dict[str, int] = {}
        token_budget = self.max_num_scheduled_tokens
        # https://github.com/vllm-project/vllm/pull/34125
        if self._pause_state == PauseState.PAUSED_ALL:
            # Do not schedule any requests when paused.
            token_budget = 0

        scheduled_spec_decode_tokens: dict[str, list[int]] = {}
        # For logging.
        scheduled_timestamp = time.monotonic()
        block_table_dict: dict[str, torch.Tensor] = {}
        cached_block_table: list[int] = []
        cached_length: list[int] = []
        dummy_block: int | None = None

        # NOTE The scheduling process is changed like below.
        # (1) vllm-rbln distinguishes
        #   between requests in the prefill and decode phases.
        #   If a request is in the prefill phase,
        #   it is given priority and processed exclusively (only one at a time).
        # (2) For (1), vllm-rbln schedules the requests WAITING -> RUNNING.
        #   In the vLLM, requests are scheduled RUNNING -> WAITING.

        req_index = 0
        # It is always empty in decode phase.
        new_computed_blocks = KVCacheBlocks(blocks=([],))
        # Record the LoRAs in scheduled_running_reqs
        # It is for checking the max_loras constraint.
        scheduled_loras: set[int] = set()
        if self.lora_config:
            scheduled_loras = set(
                req.lora_request.lora_int_id
                for req in scheduled_running_reqs
                if req.lora_request and req.lora_request.lora_int_id > 0
            )
            assert len(scheduled_loras) <= self.lora_config.max_loras

        self.kv_cache_manager.new_step_starts()

        # Chunk-resumable prefill: either run one chunk of a suspended prefill,
        # admit a new request (its first chunk), or yield a decode step after
        # RESUME_K prefill steps in a row.
        pool = [r for r in self._resume_pool
                if not r.is_finished() and r.num_computed_tokens < r.num_prompt_tokens]
        self._resume_pool = pool
        suspended = {r.request_id for r in pool}
        streak = self._resume_streak
        chunk_req, admit = None, not prefill_resume.ENABLED
        now = time.monotonic()
        if prefill_resume.BUDGET_S:  # time budget: wall time of the prefill steps run since the streak began
            spent = streak > 0 and now - self._resume_t0 >= prefill_resume.BUDGET_S
        else:
            spent = streak >= prefill_resume.RESUME_K
        if prefill_resume.PACE:
            due = self._earliest_due(now, suspended)
            spent = spent or (streak > 0 and due < now + prefill_resume.PACE_MARGIN_S)
        if _REQ_YIELD:  # [experiments] baseline: one decode step after each whole prefill, never inside one
            spent = streak > 0 and not pool
            if prefill_resume.PACE and not pool:  # strong control: start a whole prefill only if every reader's buffer covers it
                todo = [r for r in self.waiting if not prefill_resume.vision_blocked(r)]
                if todo:
                    n = prefill_resume.chunks_left(min(todo, key=lambda r: prefill_resume.chunks_left(r)
                                                       - prefill_resume.AGING * (time.time() - r.arrival_time)))
                    whole = n * 0.0664 + 2.7e-6 * prefill_resume.CHUNK * n * (n - 1) / 2  # E318 chunk cost by depth
                    self._pace_holds = self._pace_holds + 1 if due < now + whole and self._pace_holds < 400 else 0
                    spent = spent or self._pace_holds > 0
        yield_decode = (prefill_resume.ENABLED and spent
                        and any(r.request_id not in suspended for r in self.running))
        if prefill_resume.ENABLED and not yield_decode and token_budget > 0:
            left = prefill_resume.chunks_left
            if prefill_resume.AGING:  # starvation guard: each second waited counts as AGING chunks
                left = (lambda base: (lambda r: base(r) - prefill_resume.AGING
                                      * (time.time() - r.arrival_time)))(left)
            usable, queue = pool, list(self.waiting)
            hold = False  # async vision: a prefill waits for the encoder
            if prefill_resume.VISION_JOBS:
                ready = [r for r in pool if not prefill_resume.vision_blocked(r)]
                ready_queue = [r for r in queue if not prefill_resume.vision_blocked(r)]
                blocked = len(ready) < len(pool) or len(ready_queue) < len(queue)
                decodable = any(r.request_id not in suspended for r in self.running)
                if blocked and (decodable or ready or ready_queue):
                    usable, queue, hold = ready, ready_queue, True
            best = min(usable, key=left) if usable else None
            newcomer = None
            room = (len(self.running) < self._admit_cap
                    and self._pause_state == PauseState.UNPAUSED)  # PAUSED_NEW: drain the pool
            # fcfs: finish the pool, then admit the oldest waiting request.
            # sjf: finish the pool, then admit the shortest waiting prompt.
            # srpt: a waiting prompt may preempt the pool at a chunk boundary
            #       when it has fewer chunks left than every suspended prefill.
            order = prefill_resume.ORDER
            if queue and room and (order == "srpt" or not pool):
                newcomer = queue[0] if order == "fcfs" else min(queue, key=left)
            if newcomer is not None and (best is None or left(newcomer) < left(best)):
                if newcomer is not next(iter(self.waiting)):  # the admission loop takes the queue head
                    self.waiting.remove_request(newcomer)
                    self.waiting.prepend_request(newcomer)
                admit = True
            elif best is not None:
                chunk_req = best
                num_new_tokens = min(prefill_resume.CHUNK,
                                     best.num_prompt_tokens - best.num_computed_tokens)
                scheduled_running_reqs.append(best)
                req_to_new_blocks[best.request_id] = self.kv_cache_manager.empty_kv_cache_blocks
                num_scheduled_tokens[best.request_id] = num_new_tokens
                token_budget -= num_new_tokens
                req_index = 1  # this step runs one chunk only: skip the decode rows
            if chunk_req is None and not hold:  # nothing suspended to run: stock admission (also re-checks skipped_waiting)
                admit = True

        # First, schedule the WAITING requests.
        if _STOCK_SJF and len(self.waiting) > 1:  # [experiments] baseline: shortest prompt admitted first
            _queue = list(self.waiting)
            _short = min(_queue, key=lambda r: r.num_prompt_tokens)
            if _short is not _queue[0]:
                self.waiting.remove_request(_short)
                self.waiting.prepend_request(_short)
        if admit and not preempted_reqs and self._pause_state == PauseState.UNPAUSED:
            step_skipped_waiting = create_request_queue(self.policy)
            while (self.waiting or self.skipped_waiting) and token_budget > 0:
                if len(self.running) >= self._admit_cap:
                    break
                request_queue = self._select_waiting_queue_for_scheduling()
                assert request_queue is not None
                request = request_queue.peek_request()
                request_id = request.request_id
                # try to promote blocked statuses while traversing skipped queue.
                # NOTE(eunji): prefill request is allowed only one
                if req_index > 0:
                    break

                # try to promote blocked statuses while traversing skipped queue.
                if self._is_blocked_waiting_status(
                    request.status
                ) and not self._try_promote_blocked_waiting_request(request):
                    if request.status == RequestStatus.WAITING_FOR_REMOTE_KVS:
                        logger.debug(
                            "%s is still in WAITING_FOR_REMOTE_KVS state.",
                            request_id,
                        )
                    request_queue.pop_request()
                    step_skipped_waiting.prepend_request(request)
                    continue

                # Check that adding the request still respects the max_loras
                # constraint.
                if (
                    self.lora_config
                    and request.lora_request
                    and (
                        len(scheduled_loras) == self.lora_config.max_loras
                        and request.lora_request.lora_int_id not in scheduled_loras
                    )
                ):
                    # Scheduling would exceed max_loras, skip.
                    request_queue.pop_request()
                    step_skipped_waiting.prepend_request(request)
                    continue

                assert request.num_computed_tokens == 0

                # Number of tokens to be scheduled.
                # We use `request.num_tokens` instead of
                # `request.num_prompt_tokens` to consider the resumed
                # requests, which have output tokens.
                num_new_tokens = request.num_tokens

                num_new_tokens = min(num_new_tokens, token_budget)
                assert num_new_tokens > 0

                new_blocks = self.kv_cache_manager.allocate_slots(
                    request,
                    num_new_tokens,
                )

                if new_blocks is None:
                    # The request cannot be scheduled.
                    break

                # Get locally-cached tokens.
                # NOTE(eunji.lee):
                # Allocation -> Caching
                # Allocate blocks before cache lookup to prevent
                # prefix-cache hit blocks from being reused for new requests,
                # which would otherwise reduce the cache hit rate.
                # This is special logic
                # because we do not touch cache-hit blocks.
                new_computed_blocks, num_new_local_computed_tokens = (
                    self.kv_cache_manager.get_computed_blocks(request)
                )

                # Get the cached blocks for prefix caching.
                # using new_computed_blocks, num_new_local_computed_tokens
                if self.cache_config.enable_prefix_caching:
                    (
                        cached_block_table,
                        cached_length,
                    ) = self.kv_cache_manager.get_prefix_cached_blocks(
                        request,
                        new_computed_blocks,
                        num_new_local_computed_tokens,
                    )

                    # Update the block table to the return output.
                    self.update_block_table_dict(request, block_table_dict)

                if request.prefill_stats is not None:
                    num_local_cached_tokens = sum(cached_length)
                    assert num_local_cached_tokens <= request.num_prompt_tokens
                    request.prefill_stats.set(
                        num_prompt_tokens=request.num_prompt_tokens,
                        num_local_cached_tokens=num_local_cached_tokens,
                        num_external_cached_tokens=0,
                    )

                # Request was already popped from self.waiting
                # unless it was re-added above due to new_blocks being None.
                request = request_queue.pop_request()

                req_index += 1
                self.running.append(request)
                if self.log_stats:
                    request.record_event(
                        EngineCoreEventType.SCHEDULED, scheduled_timestamp
                    )
                if request.status == RequestStatus.WAITING:
                    scheduled_new_reqs.append(request)
                elif request.status == RequestStatus.PREEMPTED:
                    scheduled_resumed_reqs.append(request)
                else:
                    raise RuntimeError(f"Invalid request status: {request.status}")

                if self.lora_config and request.lora_request:
                    scheduled_loras.add(request.lora_request.lora_int_id)
                req_to_new_blocks[request_id] = self.kv_cache_manager.get_blocks(
                    request_id
                )
                if prefill_resume.ENABLED and num_new_tokens > prefill_resume.CHUNK:
                    self._resume_pool.append(request)  # runs its first chunk now
                    num_new_tokens = prefill_resume.CHUNK
                num_scheduled_tokens[request.request_id] = num_new_tokens
                token_budget -= num_new_tokens
                request.status = RequestStatus.RUNNING
                # NOTE Setting num_computed_tokens to the number of tokens hit
                # by prefix caching may cause incorrect computation
                # of new_blocks during the decode phase.
                request.num_computed_tokens = 0

                # EC Connector: track multimodal features that need remote
                # loading or local encoding for this request.
                if self.ec_connector is not None and request.has_encoder_inputs:
                    for i, feature in enumerate(request.mm_features):
                        if self.ec_connector.has_cache_item(feature.identifier):
                            self.ec_connector.update_state_after_alloc(request, i)

            # re-queue requests skipped in this pass ahead of older skipped items.
            if step_skipped_waiting:
                self.skipped_waiting.prepend_requests(step_skipped_waiting)

        # [experiments] bucket-aware decode: when DECODE_CAP < ready rows <=
        # DECODE_CAPMAX, decode only DECODE_CAP of them (least recently decoded
        # first) so the step uses the smaller graph; the rest go next step.
        cap_pick = None
        if req_index == 0 and _DECODE_CAP:  # decode steps only
            rows = [r for r in self.running if r.request_id not in suspended]
            if _DECODE_CAP < len(rows) <= _DECODE_CAPMAX:
                last = self.__dict__.setdefault("_cap_last_decoded", {})
                rows.sort(key=lambda r: (last.get(r.request_id, -1.0), r.arrival_time))
                cap_pick = {r.request_id for r in rows[:_DECODE_CAP]}
                if _DECODE_CAP_DELAY:  # cost control: make the small step cost the large one
                    time.sleep(_DECODE_CAP_DELAY)
        # Next, schedule the RUNNING requests.
        if req_index == 0:
            while req_index < len(self.running) and token_budget > 0:
                request = self.running[req_index]
                if request.request_id in suspended:  # suspended prefill: not a decode row
                    req_index += 1
                    continue
                if cap_pick is not None and request.request_id not in cap_pick:
                    req_index += 1
                    continue
                num_new_tokens = 1
                num_new_tokens = min(num_new_tokens, token_budget)

                # Make sure the input position
                # does not exceed the max model len.
                # This is necessary when using spec decoding.
                num_new_tokens = min(
                    num_new_tokens, self.max_model_len - 1 - request.num_computed_tokens
                )

                if num_new_tokens == 0:
                    # The request cannot be scheduled
                    # because one of the following reasons:
                    # 1. No new tokens to schedule. This may happen when
                    #    (1) PP>1 and we have already scheduled
                    #    all prompt tokens but they are not finished yet.
                    #    (2) Async scheduling and the request has reached
                    #    to either its max_total_tokens or max_model_len.
                    # 2. The encoder budget is exhausted.
                    # 3. The encoder cache is exhausted.
                    # NOTE(woosuk): Here, by doing `continue`
                    # instead of `break`,
                    # we do not strictly follow the FCFS scheduling policy and
                    # allow the lower-priority requests to be scheduled.
                    req_index += 1
                    continue
                with record_function_or_nullcontext("schedule: allocate_slots"):
                    while True:
                        new_blocks = self.kv_cache_manager.allocate_slots(
                            request, num_new_tokens
                        )
                        if new_blocks is not None:
                            break

                        # The request cannot be scheduled.
                        # Preempt the lowest-priority request.
                        if self.policy == SchedulingPolicy.PRIORITY:
                            preempted_req = max(
                                self.running,
                                key=lambda r: (r.priority, r.arrival_time),
                            )
                            self.running.remove(preempted_req)
                            if preempted_req in scheduled_running_reqs:
                                preempted_req_id = preempted_req.request_id
                                scheduled_running_reqs.remove(preempted_req)
                                token_budget += num_scheduled_tokens.pop(
                                    preempted_req_id
                                )
                                req_to_new_blocks.pop(preempted_req_id)
                                scheduled_spec_decode_tokens.pop(preempted_req_id, None)
                                req_index -= 1
                        else:
                            preempted_req = self.running.pop()
                        self._preempt_request(preempted_req, scheduled_timestamp)
                        preempted_reqs.append(preempted_req)
                        if preempted_req == request:
                            # No more request to preempt.
                            # Cannot schedule this request.
                            break
                if new_blocks is None:
                    # Cannot schedule this request.
                    break
                if self.cache_config.enable_prefix_caching:
                    self.update_block_table_dict(request, block_table_dict)
                # Schedule the request.
                scheduled_running_reqs.append(request)
                request_id = request.request_id
                req_to_new_blocks[request_id] = new_blocks
                num_scheduled_tokens[request_id] = num_new_tokens
                token_budget -= num_new_tokens
                if _DECODE_CAP:
                    self.__dict__.setdefault("_cap_last_decoded", {})[request_id] = time.time()
                req_index += 1

        # A capped step must schedule every picked row, else padding could
        # write a deferred row's KV block.
        assert cap_pick is None or sum(
            r.request_id in cap_pick for r in scheduled_running_reqs) == len(cap_pick)
        # [skip] speculative decoding, encoder-related tasks

        # Check if the scheduling constraints are satisfied.
        total_num_scheduled_tokens = sum(num_scheduled_tokens.values())
        assert total_num_scheduled_tokens <= self.max_num_scheduled_tokens
        assert token_budget >= 0
        assert len(self.running) <= self.max_num_running_reqs
        # Since some requests in the RUNNING queue may not be scheduled in
        # this step, the total number of scheduled requests can be smaller than
        # len(self.running).
        assert len(scheduled_new_reqs) + len(scheduled_resumed_reqs) + len(
            scheduled_running_reqs
        ) <= len(self.running)

        # Get the longest common prefix among all requests in the running queue.
        # This can be potentially used for cascade attention.
        num_common_prefix_blocks = [0] * len(self.kv_cache_config.kv_cache_groups)
        with record_function_or_nullcontext("schedule: get_num_common_prefix_blocks"):
            if self.running:
                any_request = self.running[0]
                num_common_prefix_blocks = (
                    self.kv_cache_manager.get_num_common_prefix_blocks(
                        any_request.request_id
                    )
                )

        # Construct the scheduler output.
        new_reqs_data = [
            NewRequestData.from_request(
                req, req_to_new_blocks[req.request_id].get_block_ids()
            )
            for req in scheduled_new_reqs
        ]
        with record_function_or_nullcontext("schedule: make_cached_request_data"):
            cached_reqs_data = self._make_cached_request_data(
                scheduled_running_reqs,
                scheduled_resumed_reqs,
                num_scheduled_tokens,
                scheduled_spec_decode_tokens,
                req_to_new_blocks,
            )

        # Record the request ids that were scheduled in this step.
        self.prev_step_scheduled_req_ids.clear()
        self.prev_step_scheduled_req_ids.update(num_scheduled_tokens.keys())

        # Calculate the dummy block index.
        if self.is_encoder_decoder:
            # Whisper requires a dummy block as scratch space to pad the
            # decoder's block table during the prefill step.
            # The dummy block is pinned to the last block in the pool, which
            # is removed from the free queue and never allocated to a real
            # request.
            dummy_block = self.kv_cache_manager.get_dummy_block()
        elif self.cache_config.enable_prefix_caching:
            num_decode_reqs = len(scheduled_running_reqs)
            if num_decode_reqs > 0 and num_decode_reqs < self.max_num_running_reqs:
                dummy_block = self.kv_cache_manager.get_dummy_block()

        scheduler_output = RBLNSchedulerOutput(
            scheduled_new_reqs=new_reqs_data,
            scheduled_cached_reqs=cached_reqs_data,
            num_scheduled_tokens=num_scheduled_tokens,
            total_num_scheduled_tokens=total_num_scheduled_tokens,
            scheduled_spec_decode_tokens=scheduled_spec_decode_tokens,
            scheduled_encoder_inputs=None,
            num_common_prefix_blocks=num_common_prefix_blocks,
            preempted_req_ids={req.request_id for req in preempted_reqs},
            # finished_req_ids is an existing state in the scheduler,
            # instead of being newly scheduled in this step.
            # It contains the request IDs that are finished in between
            # the previous and the current steps.
            finished_req_ids=self.finished_req_ids,
            free_encoder_mm_hashes=self._pending_free_mm_hashes,
            new_block_ids_to_zero=None,  # It is used for Mamba models
            block_table_dict=block_table_dict,
            cached_block_table=cached_block_table,
            cached_length=cached_length,
            dummy_block=dummy_block,
        )

        # Build the connector meta for ECConnector.
        # Also pre-fetch mm_hashes from the waiting queue so the consumer
        # can pull encoder caches in the background before they are needed.
        if self.ec_connector is not None:
            for request in self.waiting:
                if request.has_encoder_inputs:
                    for i, feature in enumerate(request.mm_features):
                        if self.ec_connector.has_cache_item(feature.identifier):
                            self.ec_connector.update_state_after_alloc(request, i)

            ec_meta: ECConnectorMetadata = self.ec_connector.build_connector_meta(
                scheduler_output
            )
            scheduler_output.ec_connector_metadata = ec_meta

        with record_function_or_nullcontext("schedule: update_after_schedule"):
            self._update_after_schedule(scheduler_output)
        # self._update_after_schedule(scheduler_output)

        self._pending_free_mm_hashes = []
        self._resume_streak = streak + 1 if scheduled_new_reqs or chunk_req is not None else 0
        if self._resume_streak == 1:
            self._resume_t0 = now
        return scheduler_output

    def add_request(self, request: Request) -> None:
        super().add_request(request)
        if (prefill_resume.ASYNC_VISION and request.mm_features
                and prefill_resume.VISION_SUBMIT is not None):
            prefill_resume.VISION_SUBMIT(request)

    def _free_request(self, request: Request, delay_free_blocks: bool = False):
        for job, _ in prefill_resume.VISION_JOBS.pop(request.request_id, ()):
            job.cancel()
        # Capture mm hashes and notify the EC connector before super()
        # tears the request down — base._free_blocks deletes self.requests[id]
        # so we can't recover mm_features afterwards.
        if request.mm_features:
            if self.ec_connector is not None:
                self.ec_connector.request_finished(request)
            self._pending_free_mm_hashes.extend(
                f.identifier for f in request.mm_features
            )
        return super()._free_request(request, delay_free_blocks=delay_free_blocks)

    def update_block_table_dict(
        self, request: Request, block_table_dict: dict[str, torch.Tensor]
    ) -> None:
        request_id = request.request_id
        block_table = self.kv_cache_manager.get_block_table(request_id)
        block_table_dict[request_id] = block_table

    def _preempt_request(
        self,
        request: Request,
        timestamp: float,
    ) -> None:
        assert request.status == RequestStatus.RUNNING, (
            "Only running requests can be preempted"
        )
        preempted_blocks = self.kv_cache_manager.get_block_ids(request.request_id)[0]
        self.kv_cache_manager.free(request, preemption=True)
        if not self.cache_config.enable_prefix_caching:
            preempted_blocks = [block_idx - 1 for block_idx in preempted_blocks]
        logger.warning(
            "Request %s is preempted. Freed block(s): %s Already generated tokens: %d",
            request.request_id,
            preempted_blocks,
            len(request.output_token_ids),
        )
        if prefill_resume.ENABLED:
            # A preempted request would be re-prefilled with its output tokens
            # while a chunk generator may still hold its freed KV block.
            raise RuntimeError("preemption is not supported with chunk-resumable "
                               "prefill; use max_num_seqs <= number of KV blocks")
        request.status = RequestStatus.PREEMPTED
        request.num_computed_tokens = 0
        request.num_preemptions += 1
        if self.log_stats:
            request.record_event(EngineCoreEventType.PREEMPTED, timestamp)

        # Put the request back to the waiting queue.
        self.waiting.prepend_request(request)

    def _earliest_due(self, now: float, suspended: set[str]) -> float:
        """Earliest time a reader (PACE token/s from its first token) runs out of delivered tokens."""
        seen: dict[str, tuple[int, float]] = {}
        for r in self.running:
            n = r.num_output_tokens
            if r.request_id in suspended or n == 0:
                continue
            had, due = self._pace.get(r.request_id, (0, now))
            if n > had:
                due = max(due, now) + (n - had) / prefill_resume.PACE
            seen[r.request_id] = (n, due)
        self._pace = seen
        return min((d for _, d in seen.values()), default=float("inf"))


# [experiments] engine event log (VLLM_RBLN_EVENT_LOG, JSON lines): request
# enqueue, first admission (with the admission cap) and running-set size.
_EVENT_LOG = os.environ.get("VLLM_RBLN_EVENT_LOG", "")
# [experiments] stock baseline that admits the shortest waiting prompt first.
_STOCK_SJF = os.environ.get("VLLM_RBLN_STOCK_SJF", "0") == "1"
_REQ_YIELD = os.environ.get("VLLM_RBLN_PREFILL_REQ_YIELD", "0") == "1"
# [experiments] bucket-aware decode (0 = off).
_DECODE_CAP = int(os.environ.get("VLLM_RBLN_DECODE_CAP", "0"))
_DECODE_CAPMAX = int(os.environ.get("VLLM_RBLN_DECODE_CAPMAX", "26"))
_DECODE_CAP_DELAY = float(os.environ.get("VLLM_RBLN_DECODE_CAP_DELAY", "0"))
_ADMIT_CAP_FILE = os.environ.get("VLLM_RBLN_ADMIT_CAP_FILE", "")
_event_file = None


def _emit(*data):
    global _event_file
    if _event_file is None:
        _event_file = open(_EVENT_LOG, "a", buffering=1)
    print(json.dumps(data, separators=(",", ":")), file=_event_file)


def _occupancy(self):
    n = len(self.running)
    if getattr(self, "_event_n", None) != n:
        _emit("occ", time.monotonic(), n)
        self._event_n = n


_base_add_request = RBLNOptimumScheduler.add_request
_base_schedule = RBLNOptimumScheduler.schedule
_base_update_from_output = RBLNOptimumScheduler.update_from_output


def _add_request(self, request, *args, **kwargs):
    if _ADMIT_CAP_FILE and not self.running and not self.waiting:
        with open(_ADMIT_CAP_FILE) as f:
            self._admit_cap = int(f.read())
    if _EVENT_LOG:
        _emit("enqueue", time.monotonic(), request.request_id)
    return _base_add_request(self, request, *args, **kwargs)


def _schedule(self):
    out = _base_schedule(self)
    if _EVENT_LOG:
        stamp = time.monotonic()
        for req in out.scheduled_new_reqs:
            _emit("admit", stamp, req.req_id, self._admit_cap)
        _occupancy(self)
    return out


def _update_from_output(self, *args, **kwargs):
    result = _base_update_from_output(self, *args, **kwargs)
    if _EVENT_LOG:
        _occupancy(self)
    return result


RBLNOptimumScheduler.add_request = _add_request
RBLNOptimumScheduler.schedule = _schedule
RBLNOptimumScheduler.update_from_output = _update_from_output
