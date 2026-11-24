# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at:

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Chunk-resumable prefill, host only (no device, no model files).

The real scheduler, the runner's `_resume_chunk_step` and the model's
`pad_decoder_items` drive a shadow KV array that records which token of which
request each position holds; every read checks it.

`python tests/v1/core/test_prefill_resume.py` (run where `import vllm_rbln` is
the vendor v0.11.0 package) prints VENDOR_TRACE.
"""

import hashlib
import json
import random
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch
from vllm.sampling_params import SamplingParams
from vllm.v1.core.sched.interface import PauseState
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
)
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus

from vllm_rbln.v1.core import optimum_scheduler

C = 256
CTX = 4096
# Scheduler decisions of vllm-rbln v0.11.0 (95c7a25a) over trace()'s workloads.
VENDOR_TRACE = "4eb0647e62046955750ce733d407b15c64068ca85e05ad88530893302971f3f3"


def make(slots=4, ctx=CTX, policy="fcfs"):
    cfg = NS(
        scheduler_config=NS(
            max_num_seqs=slots, max_num_scheduled_tokens=None,
            max_num_batched_tokens=ctx, policy=policy, async_scheduling=False,
            is_multimodal_model=False),
        cache_config=NS(enable_prefix_caching=False, num_gpu_blocks=slots + 1,
                        block_size=ctx, enable_kv_cache_events=False),
        lora_config=None, kv_events_config=None,
        parallel_config=NS(data_parallel_rank=0),
        observability_config=NS(kv_cache_metrics=False, enable_mfu_metrics=False),
        model_config=NS(is_encoder_decoder=False, max_model_len=ctx,
                        hf_config=NS(architectures=["Qwen3ForCausalLM"]),
                        enable_return_routed_experts=False),
        ec_transfer_config=None, additional_config={})
    spec = FullAttentionSpec(block_size=ctx, num_kv_heads=1, head_size=1,
                             dtype=torch.float32)
    return optimum_scheduler.RBLNOptimumScheduler(
        vllm_config=cfg,
        kv_cache_config=KVCacheConfig(
            num_blocks=slots + 1, kv_cache_tensors=[],
            kv_cache_groups=[KVCacheGroupSpec(["l"], spec)]),
        structured_output_manager=NS(should_advance=lambda r: False,
                                     grammar_bitmask=lambda *a: None),
        block_size=ctx, log_stats=False)


def req(i, n, out=4, t=1.0, priority=0):
    return Request(
        request_id=f"r{i}", prompt_token_ids=[1] * n,
        sampling_params=SamplingParams(max_tokens=out, ignore_eos=True, temperature=0),
        pooling_params=None, arrival_time=t, priority=priority)


def finish_step(s, o):
    """Feed back one token per request whose prompt is done."""
    ids = list(o.num_scheduled_tokens)
    tokens = [[7] if (r := s.requests.get(i)) is None
              or r.num_computed_tokens >= r.num_prompt_tokens else [] for i in ids]
    s.update_from_output(o, ModelRunnerOutput(
        req_ids=ids, req_id_to_index={k: j for j, k in enumerate(ids)},
        sampled_token_ids=tokens))


def trace():
    steps = []
    for seed in range(8):
        rng = random.Random(seed)
        s, i = make(rng.choice([1, 3, 8]), 8192, rng.choice(["fcfs", "priority"])), 0
        for _ in range(300):
            while rng.random() < .25 and i < 60:
                n = rng.choice([1, 255, 256, 257, 512, 700, 3000, 8000])
                s.add_request(req(i, n, rng.randint(1, 12), 1e9 + i, rng.randint(0, 2)))
                i += 1
            if rng.random() < .03 and s.requests:
                s.finish_requests(rng.choice(sorted(s.requests)), RequestStatus.FINISHED_ABORTED)
            if not s.has_requests():
                continue
            o = s.schedule()
            steps.append([[(r.req_id, r.block_ids[0]) for r in o.scheduled_new_reqs],
                          list(o.scheduled_cached_reqs.req_ids),
                          dict(o.num_scheduled_tokens), sorted(o.finished_req_ids)])
            finish_step(s, o)
    return hashlib.sha256(json.dumps(steps).encode()).hexdigest()


@pytest.fixture
def clock(monkeypatch):
    now = [1e6]
    monkeypatch.setattr(optimum_scheduler, "time", NS(
        time=lambda: now[0], monotonic=lambda: now[0], sleep=lambda x: None))
    return now


@pytest.fixture
def resume(monkeypatch):
    from vllm_rbln import prefill_resume

    def on(order="srpt", budget=0., aging=4.):
        for name, value in dict(RESUME_K=3, ENABLED=True, CHUNK=C, ORDER=order,
                                AGING=aging, BUDGET_S=budget).items():
            monkeypatch.setattr(prefill_resume, name, value)
    return on


def run_shadow(clock, seeds=12, steps=400):
    """Random workloads on the shadow KV. Returns (corrupt reads, saturated
    padding steps, most prefills suspended at once)."""
    from vllm_rbln.model_executor.models.optimum.model_base import (
        RBLNOptimumDecoderMixin as Mixin,
    )
    from vllm_rbln.v1.worker.optimum_model_runner import RBLNOptimumModelRunner as Runner

    bad = saturated = most = 0
    for seed in range(seeds):
        rng = random.Random(seed)
        slots = rng.choice([1, 2, 4, 8])
        buckets = sorted({slots} | {b for b in (1, 2, 4) if b < slots})
        s = make(slots)
        owner = np.full((slots, CTX), -1)  # request number (-2/-3: junk)
        token = np.full((slots, CTX), -1)  # token position
        model = NS(resume_generators={}, compute_logits=lambda h, _: h,
                   available_blocks=torch.arange(slots, dtype=torch.int16),
                   decoder_batch_size=slots)
        w = NS(_resume_chunks={}, model=model, requests={}, execute_model_state=None,
               _update_states=lambda o: None, _log_step=lambda *a: None,
               _resume_partial_output=lambda: None)
        i = 0

        def check(rid, upto):
            b, n = w.requests[rid].block_ids[0][0] - 1, int(rid[1:])
            return not ((owner[b, :upto] == n).all()
                        and (token[b, :upto] == np.arange(upto)).all())

        def chunks(rid, prompt, b):
            nonlocal bad
            for left in range(0, prompt, C):
                end = min(left + C, prompt)
                owner[b, left:left + C] = -2  # the graph writes the whole chunk
                owner[b, left:end], token[b, left:end] = int(rid[1:]), np.arange(left, end)
                bad += check(rid, end)
                yield torch.zeros(1, 1, 1) if end == prompt else None

        for _ in range(steps):
            clock[0] += rng.choice([.005, .066, .066, .066, .2])
            while rng.random() < .2 and i < 40:
                n = rng.choice([1, 255, 256, 257, 512, 513, 768, 1024, 2048, 3840, 4000, 4090])
                s.add_request(req(i, n, rng.choice([1, 4, 30, 60]), clock[0]))
                i += 1
            if rng.random() < .04 and s.requests:
                s.finish_requests(rng.choice(sorted(s.requests)), RequestStatus.FINISHED_ABORTED)
            if not s.has_requests():
                continue
            o = s.schedule()
            ids = list(o.num_scheduled_tokens)
            done, _ = Runner._resume_chunk_step(w, o)
            w.execute_model_state = None
            if not done and o.scheduled_new_reqs:
                (d,) = o.scheduled_new_reqs
                w.requests[d.req_id] = NS(block_ids=d.block_ids)
                gen = chunks(d.req_id, s.requests[d.req_id].num_prompt_tokens, d.block_ids[0][0] - 1)
                if next(gen) is None:
                    model.resume_generators[d.req_id], w._resume_chunks[d.req_id] = gen, 1
            elif not done and ids:
                assert not set(ids) & set(w._resume_chunks), "suspended row decoded"
                pos = [s.requests[r].num_computed_tokens - 1 for r in ids]
                block = [w.requests[r].block_ids[0][0] - 1 for r in ids]
                width = next(b for b in buckets if b >= len(ids))
                _, pp, pb = Mixin.pad_decoder_items(
                    model, torch.zeros(len(ids), 1, dtype=torch.int64),
                    torch.tensor(pos, dtype=torch.int32).view(-1, 1),
                    torch.tensor(block, dtype=torch.int16).view(-1, 1), None, width, None)
                for row in range(len(ids), width):
                    owner[int(pb[row, 0]), int(pp[row, 0])] = -3
                for r, p, b in zip(ids, pos, block):
                    owner[b, p], token[b, p] = int(r[1:]), p
                    bad += check(r, p + 1)
            most = max(most, len(w._resume_chunks))
            finish_step(s, o)
        saturated += getattr(model, "resume_pad_saturated", 0)
    return bad, saturated, most


def test_disabled_matches_vendor():
    assert trace() == VENDOR_TRACE


@pytest.mark.parametrize("order,budget", [("srpt", 0.), ("srpt", .62), ("fcfs", 0.), ("sjf", .62)])
def test_kv_is_never_corrupted(clock, resume, order, budget):
    resume(order, budget)
    bad, saturated, most = run_shadow(clock)
    assert bad == 0
    assert saturated > 0 and most >= (2 if order == "srpt" else 1)  # the hard states were reached


def test_shadow_detects_missing_padding_rule(clock, resume, monkeypatch):
    resume()
    monkeypatch.setenv("VLLM_RBLN_PREFILL_PAD_RULE", "0")
    assert run_shadow(clock)[0] > 0


@pytest.mark.parametrize("n,steps", [(256, 1), (257, 2), (512, 2), (513, 3)])
def test_chunk_count(clock, resume, n, steps):
    resume()
    s = make()
    s.add_request(req(0, n, t=clock[0]))
    count = 0
    while s.requests["r0"].num_output_tokens == 0:
        finish_step(s, s.schedule())
        count += 1
    assert count == steps


def test_pause_wait_drains_the_suspended_prefill(clock, resume):
    resume()
    s = make()
    s.add_request(req(0, 3000, t=clock[0]))
    finish_step(s, s.schedule())
    s.add_request(req(1, 300, t=clock[0]))  # shorter: SRPT would admit it
    s.set_pause_state(PauseState.PAUSED_NEW)
    for _ in range(40):
        if "r0" not in s.requests:
            break
        finish_step(s, s.schedule())
    assert "r0" not in s.requests and s.requests["r1"].num_computed_tokens == 0


def test_startup_guards(resume):
    from vllm_rbln import prefill_resume

    resume()
    ok = dict(use_attention_mask=False, use_position_ids=False, use_lora=False,
              use_global_attention=True, use_local_attention=False, logits_to_keep=1,
              output_hidden_states=False, prefill_chunk_size=C,
              kvcache_block_size=CTX, max_seq_len=CTX)

    def model(supported=True, **change):
        runtime = NS(rbln_config=NS(**dict(ok, **change)))
        return NS(supports_prefill_resume=supported, model=NS(prefill_decoder=runtime))
    prefill_resume.check_model(model())
    for bad in (model(supported=False), model(kvcache_block_size=CTX // 2),
                model(prefill_chunk_size=128), model(use_attention_mask=True)):
        with pytest.raises(ValueError):
            prefill_resume.check_model(bad)
    with pytest.raises(ValueError):
        make(policy="priority")


if __name__ == "__main__":
    print(optimum_scheduler.__file__, trace())
