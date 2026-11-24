# Copyright 2025 Rebellions Inc. All rights reserved.
# Modifications: chunk-resumable prefill scheduling (research fork).

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at:

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Chunk-resumable prefill on the existing static prefill graph.

The stock scheduler runs a whole prompt (every chunk of the static prefill
graph) in one step, so decode rows wait for the longest prefill. Here a long
prefill runs one chunk per step: after BUDGET_S seconds of prefill steps (or,
with BUDGET_S = 0, after RESUME_K steps) the scheduler yields one decode step,
and a suspended prefill resumes at the next chunk boundary. The budget is
checked before a chunk starts, so a decode gap can reach budget + one chunk
(+ its vision windows) + one decode step. The next prefill is the one with the
fewest chunks left, minus AGING chunks per second since arrival: a fixed virtual
deadline, arrival + chunks left / AGING. Padding rows of a decode step never
write below a suspended prefill's next position (VLLM_RBLN_PREFILL_PAD_RULE).
The static graphs are unchanged.

Requires: one KV block per request, FCFS policy, no prefix caching, no
preemption, and a supported adapter (checked at startup).

Settings are read once at import (the scheduler reads them every step).
"""

import torch

import vllm_rbln.rbln_envs as envs

RESUME_K: int = envs.VLLM_RBLN_PREFILL_RESUME_K  # 0 = stock behaviour
CHUNK: int = envs.VLLM_RBLN_PREFILL_CHUNK  # must equal the graph's prefill_chunk_size
ENABLED: bool = RESUME_K > 0
ORDER: str = envs.VLLM_RBLN_PREFILL_ORDER  # srpt | sjf | fcfs
assert ORDER in ("srpt", "sjf", "fcfs"), ORDER
AGING: float = envs.VLLM_RBLN_PREFILL_AGING  # chunks of priority per second waited
BUDGET_S: float = envs.VLLM_RBLN_PREFILL_BUDGET_S  # 0 = yield after RESUME_K steps
PACE: float = envs.VLLM_RBLN_PREFILL_PACE  # reader token/s; 0 = off
PACE_MARGIN_S: float = envs.VLLM_RBLN_PREFILL_PACE_MARGIN_S  # one chunk + one decode step
LAZY_VISION: bool = envs.VLLM_RBLN_PREFILL_LAZY_VISION
ASYNC_VISION: bool = envs.VLLM_RBLN_PREFILL_ASYNC_VISION
VISION_SUBMIT = None  # set by the model adapter: submit_vision(request), same process as the scheduler
VISION_JOBS: dict = {}  # request id -> [(future, first token position)] in prompt order


def chunks_left(request) -> int:
    """Remaining prefill chunks of a scheduler request."""
    return -(-(request.num_prompt_tokens - request.num_computed_tokens) // CHUNK)


def vision_blocked(request) -> bool:
    """True if the request's next chunk reads a vision window still encoding."""
    end = request.num_computed_tokens + CHUNK
    return any(pos < end and not job.done()
               for job, pos in VISION_JOBS.get(request.request_id, ()))


def _validate(runtime):
    config = runtime.rbln_config
    if (config.use_attention_mask or config.use_position_ids or config.use_lora
            or not config.use_global_attention or config.use_local_attention
            or config.logits_to_keep != 1 or config.output_hidden_states):
        raise ValueError("chunk-resumable prefill expects a text prefill graph "
                         "with global attention and one output logit row")
    if config.prefill_chunk_size != CHUNK:
        raise ValueError(f"VLLM_RBLN_PREFILL_CHUNK={CHUNK} but the prefill graph "
                         f"chunk is {config.prefill_chunk_size}")
    if config.kvcache_block_size != config.max_seq_len:
        # The padding rule tracks one KV block per suspended prefill.
        raise ValueError("chunk-resumable prefill needs one KV block per request "
                         f"(kvcache_block_size {config.kvcache_block_size} != "
                         f"max_seq_len {config.max_seq_len})")
    return config


def check_model(model):
    """Load-time guard: an adapter that does not run prefill through the chunk
    generators would run the whole prompt in the first step while the scheduler
    still counts chunks, and emit wrong tokens silently."""
    if not getattr(model, "supports_prefill_resume", False):
        raise ValueError("chunk-resumable prefill (VLLM_RBLN_PREFILL_RESUME_K>0) "
                         f"does not support {type(model).__name__}")
    _validate(model.model.prefill_decoder)


def prefill_chunks(runtime, embeddings, cache_positions, position_embeddings,
                   block_table, visual_pos_mask=None, deepstack_embeds=None, fill=None):
    """Run a prompt one graph call per chunk; yield None after every chunk but
    the last, and the logits after the last. Immutable inputs are prepared once,
    and absolute positions are kept, so the KV cache is identical to a whole
    prefill. Qwen3-VL side inputs (visual_pos_mask [1, T], deepstack_embeds
    [layers, T, hidden]) are sliced per chunk like the stock prefill loop;
    without them image tokens would lose their deepstack features.
    fill(end, embeddings, deepstack_embeds), if given, runs before each chunk
    and must write the vision features of every token before `end` in place."""
    from optimum.rbln.utils.runtime_utils import RBLNPytorchRuntime

    config = _validate(runtime)
    table, _, external = runtime.page_table_manager.get_block_tables_if_needed(
        runtime.batch_size, cache_positions, phase=runtime.phase,
        block_tables=block_table,
    )
    if not external:
        raise ValueError("expected a caller-owned KV block table")
    width = config.prefill_chunk_size
    tokens = embeddings.shape[1]
    last = ((tokens - 1) // width) * width
    outputs, logits, _ = runtime._prepare_prefill_outputs(tokens)
    padded = last + width
    text_only = visual_pos_mask is None or deepstack_embeds is None
    if text_only:  # one chunk of zeros, reused (a whole-prompt buffer is 800 MB at 32K)
        no_visual = torch.zeros(1, width, dtype=torch.bool)
        no_deepstack = torch.zeros(runtime.num_deepstack_layers, width,
                                   embeddings.shape[-1], dtype=embeddings.dtype)
    else:  # pad to whole chunks with False / 0, as the stock loop does
        visual_pos_mask = torch.nn.functional.pad(
            visual_pos_mask.to(torch.bool), (0, padded - tokens), value=False)
        deepstack_embeds = torch.nn.functional.pad(
            deepstack_embeds.to(embeddings.dtype), (0, 0, 0, padded - tokens), value=0)
    full_index = torch.tensor(width - 1, dtype=torch.int16)
    last_index = torch.tensor((tokens - 1) % width, dtype=torch.int16)
    for i, left in enumerate(range(0, tokens, width)):
        final = left == last
        if fill is not None:  # lazy vision: encode the windows this chunk reads
            fill(left + width, embeddings, deepstack_embeds)
        if final:
            inputs, positions, _, _, rope, padding, *_ = runtime._prepare_prefill_inputs(
                embeddings[:, last:], cache_positions[:, last:],
                position_embed=position_embeddings[:, :, :, last:, :])
            positions = positions + padding
        else:
            inputs = embeddings[:, left:left + width]
            positions = cache_positions[:, left:left + width]
            rope = position_embeddings[:, :, :, left:left + width, :]
        RBLNPytorchRuntime.forward(
            runtime, inputs, positions, table, rope,
            last_index if final else full_index,
            no_visual if text_only else visual_pos_mask[:, left:left + width],
            no_deepstack if text_only else deepstack_embeds[:, left:left + width].contiguous(),
            out=outputs[i],
        )
        yield logits if final else None


def prefill_chunks_text(runtime, input_ids, cache_position, block_tables):
    """Text decoder-only prefill graph: the same per-chunk loop as optimum-rbln's
    RBLNRuntimeModel.prefill_forward (no attention mask, LoRA or local
    attention), one graph call per yield -- None after every chunk but the
    last, the logits after the last. The KV cache matches a whole prefill."""
    from optimum.rbln.utils.runtime_utils import RBLNPytorchRuntime

    config = _validate(runtime)
    inputs = runtime.inputs_embeddings_if_needed(input_ids, None)
    table, local, external = runtime.page_table_manager.get_block_tables_if_needed(
        runtime.batch_size, cache_position, phase=runtime.phase,
        block_tables=block_tables,
    )
    if not external:
        raise ValueError("expected a caller-owned KV block table")
    inputs, cache_position, _, _, position_embed, _, query_length, _ = (
        runtime._prepare_prefill_inputs(inputs, cache_position, None, None, None))
    outputs, logits, _ = runtime._prepare_prefill_outputs(query_length, None)
    width = config.prefill_chunk_size
    for i, left in enumerate(range(0, query_length, width)):
        final = left + width >= query_length
        query_position = torch.tensor((query_length - 1) % width if final else width - 1,
                                      dtype=torch.int16)
        RBLNPytorchRuntime.forward(
            runtime, inputs[:, left:left + width], cache_position[:, left:left + width],
            table, local,
            None if position_embed is None else position_embed[:, :, :, left:left + width, :],
            query_position, None, None, None, out=outputs[i],
        )
        yield logits if final else None
