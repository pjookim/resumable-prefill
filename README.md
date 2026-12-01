# Resumable Prefill

[![Based on vllm-rbln v0.11.0](https://img.shields.io/badge/based%20on-vllm--rbln%20v0.11.0-lightgrey)](https://github.com/RBLN-SW/vllm-rbln)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](./LICENSE)

Resumable Prefill is a scheduling extension for [vllm-rbln](https://github.com/RBLN-SW/vllm-rbln) that keeps token streams from freezing on RBLN NPUs while new requests are being processed. It builds on vllm-rbln v0.11.0 and is not an official Rebellions release.

<p align="center">
  <img src="assets/resumable-prefill/fig1_execution.png" width="60%" alt="Execution trace before and after">
</p>
<p align="center"><em>The same request arrivals on the same NPU, measured. Top: vllm-rbln v0.11.0. Bottom: with Resumable Prefill.</em></p>

## Motivation

On RBLN NPUs, image encoding, prefill, and decode are separate compiled graphs that take turns on the same device. vllm-rbln v0.11.0 processes the whole input of a new request before it returns to decoding. When a few long prompts or image-heavy requests arrive together, every response that is already streaming stops until they are done. In the trace above, request A receives no token for 9.4 s.

## How it works

Resumable Prefill lets the input processing of a request be paused partway and picked up again later, so that decoding gets a turn at regular intervals. Requests with many images can be paused between images as well.

Everything happens in host-side scheduling. The compiled graphs and the device configuration stay as they are, and the feature is off unless enabled. The changes relative to v0.11.0 are listed in [this diff](https://github.com/pjookim/resumable-prefill/compare/95c7a25a...main).

## Results

Qwen3-VL-8B on one ATOM-Max card, with mixed text and image requests (47.5% contain images) arriving at 1.0 req/s:

| | vllm-rbln v0.11.0 | Resumable Prefill |
| --- | ---: | ---: |
| Longest token gap per request (p95) | 10.75 s | 0.84 s |
| Requests meeting the SLO | 39% | 92% |
| Arrival rate sustained under the SLO | 0.18 req/s | 1.08 req/s |
| Saturation throughput | 1.395 req/s | 1.396 req/s |

The SLO requires a timely first token (within 1 s, or 5× the request's solo TTFT if that is larger) and no token gap over 1 s. The sustained rate is the highest one at which 90% of requests meet it.

The trade-offs we measured:

- Requests with four or more images wait longer for their first token (median 1.86 s → 2.12 s).
- Ordinary token gaps get slightly longer at 1.0 req/s and below (p99 over all gaps: 0.54 s → 0.74 s).
- The gain in sustained rate comes from the token-gap condition. Under a TTFT-only SLO, v0.11.0 already sustains 0.81 req/s.

Generated tokens match v0.11.0 on all 236 requests compared under greedy decoding.

## Getting started

### Install

The `vllm-rbln` package on PyPI is the upstream release and does not include this work, so install from source. `rebel-compiler` and `optimum-rbln` 0.11.0 are required.

```bash
git clone https://github.com/pjookim/resumable-prefill.git
cd resumable-prefill
pip install -e . --extra-index-url https://wheels.vllm.ai/0.22.0/cpu --extra-index-url https://download.pytorch.org/whl/cpu
```

### Run

```bash
export VLLM_RBLN_PREFILL_RESUME_K=10      # > 0 enables Resumable Prefill
export VLLM_RBLN_PREFILL_BUDGET_S=0.62    # seconds of input processing before decode gets a turn
export VLLM_RBLN_PREFILL_LAZY_VISION=1    # allow pausing between images (Qwen3-VL)

vllm serve <compiled-model-dir> --max-num-seqs 36 --max-model-len 8192 \
  --max-num-batched-tokens 8192 --block-size 8192 --no-enable-prefix-caching
```

A smaller budget shortens token gaps and delays first tokens. Unsetting `VLLM_RBLN_PREFILL_RESUME_K` gives plain v0.11.0 behavior. The full list of options is in [`rbln_envs.py`](vllm_rbln/rbln_envs.py).

### Test

The scheduling logic has tests that run without an NPU.

```bash
pytest tests/v1/core/test_prefill_resume.py
```

## Repository layout

The rest of the tree is vllm-rbln v0.11.0. The implementation lives in these files.

| Path | Contents |
| --- | --- |
| [`vllm_rbln/prefill_resume.py`](vllm_rbln/prefill_resume.py) | Core of Resumable Prefill |
| [`vllm_rbln/v1/core/optimum_scheduler.py`](vllm_rbln/v1/core/optimum_scheduler.py) | Scheduling decisions |
| [`vllm_rbln/v1/worker/optimum_model_runner.py`](vllm_rbln/v1/worker/optimum_model_runner.py) | Step execution and timing log |
| [`vllm_rbln/model_executor/models/optimum/`](vllm_rbln/model_executor/models/optimum/) | Model adapters (text decoder, Qwen3-VL) |
| [`tests/v1/core/test_prefill_resume.py`](tests/v1/core/test_prefill_resume.py) | Host-only tests |

## Requirements and limitations

- Supported models are decoder-only text models on the optimum path and Qwen3-VL. Others are rejected at startup.
- Prefix caching must be disabled, the scheduling policy must be the default `fcfs`, and the graph must be compiled with one KV cache block per request.
- A graph call cannot be interrupted, so a token gap can run somewhat past the configured budget.
- Tested with Qwen3-VL-8B and 2B on ATOM-Max with RBLN SDK 0.11.0. Other models, devices, and SDK versions are untested.

## Acknowledgments and license

This work builds on [vllm-rbln](https://github.com/RBLN-SW/vllm-rbln) by Rebellions and is released under the same Apache License 2.0. See [LICENSE](./LICENSE). For model compilation and general serving options, refer to the [vllm-rbln documentation](https://docs.rbln.ai/software/model_serving/vllm_support/vllm-rbln.html).

Please open issues about Resumable Prefill in this repository, not with Rebellions support.
