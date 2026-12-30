# PrismML Bonsai 27B on one NVIDIA B300

This directory is a standalone TritRun distribution. It includes the CUDA
engine, Python bindings, GGUF tokenizer, batching scheduler, CUDA sampler,
HTTP server and tests. You can copy just this directory onto a Linux host.
No private repositories, service credentials or Python path changes are needed.

## Install

Use Ubuntu 24.04 x86-64, Python 3.12 with venv, a C++17 compiler, curl,
a B300 with a compatible NVIDIA driver, and the CUDA 12.8 development
toolkit including nvcc and CUB. Run from this directory. Use a single
visible GPU and a dedicated process. Installation requires internet access.

    sha256sum -c SHA256SUMS
    export CUDA_VISIBLE_DEVICES=0
    bash run.sh setup
    bash run.sh test

Setup builds two shared libraries for sm_100 and downloads the
[PTQ1_0 GGUF](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF)
from the revision pinned in model.sh. Review the model provider's terms before
use. To use a local copy, place the same file here as bonsai.gguf. The launcher
verifies the SHA-256 before loading it. A failed checksum leaves an existing
file untouched. Tests use CPU fixtures and a host C++ compiler.

## Validate and serve

With the GPU free, compare paired and four-way prefill against isolated greedy
generation for eight prompts. This diagnostic stops on a token mismatch.
It runs in a separate process. Keep its output for investigation.

    bash run.sh parity > parity.jsonl
    bash run.sh serve

In another terminal, from the same directory, run the live HTTP check and
send a chat request.

    bash run.sh smoke
    curl -fsS http://127.0.0.1:8000/health
    curl -fsS http://127.0.0.1:8000/v1/chat/completions \
      -H 'Content-Type: application/json' \
      -d '{"model":"tritrun","messages":[{"role":"user","content":"Why is the sky blue?"}],"max_tokens":128}'

The server binds to loopback and has no authentication. Keep it behind a
trusted access layer. Stop with Ctrl-C before rebuilding or running parity.
A failed engine reports HTTP 503. Inspect stderr and restart after correcting
the problem. Do not run multiple workers on the same GPU.

## Interface and limits

- POST /v1/completions takes one prompt string or a list of token IDs.
- POST /v1/chat/completions accepts system, user and assistant text messages.
- Set stream to true for server-sent events. The final event is [DONE].
- Generation accepts max_tokens (default 256), temperature (default zero for
  greedy), top_p, top_k, min_p, seed and ignore_eos. Unsupported fields return
  HTTP 400. The server implements this subset of the OpenAI interface.
- 128 active slots share one engine. Each sequence has 4,096 tokens including
  chat formatting and output. The queue holds up to 128 additional requests.
  Full queues return HTTP 503.
- The engine uses FP16 KV, exact batch mode, no drafts and up to four
  simultaneous 128-token prompt chunks. Short tails use individual calls.
  Sampling uses the CUDA nucleus kernel.

This is an evaluation recipe. Validate the target GPU, output quality and
latency before routing customer traffic. No production qualification or
performance result is implied by the host tests.
