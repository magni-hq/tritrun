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
    EVIDENCE="$PWD/acceptance-01" bash run.sh accept
    .venv/bin/python -B qualify.py "$PWD/load-01"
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
- Set stream to true for server-sent events. Set `stream_options` to
  `{"include_usage":true}` to receive final token counts with empty choices
  before [DONE].
- Generation accepts max_tokens (default 256), temperature (default zero for
  greedy), top_p, top_k, min_p, seed and ignore_eos. Forced generation
  masks Bonsai end tokens before greedy selection or sampling. Rebuild
  both libraries after updating the recipe. Unsupported fields return
  HTTP 400. The server implements this subset of the OpenAI interface.
- 128 active slots share one engine. Each sequence has 4,096 tokens including
  chat formatting and output. The queue holds up to 128 additional requests.
  Full queues return HTTP 503.
- Everyone receiving an answer gets one token per decode step. Between two
  decode steps the server reads at most eight 128-token prompt chunks: one
  for the oldest prompt, then the prompt with the fewest tokens left, to its
  end, then the next. Prompts at the same position are read together, up to
  the profile's width. New requests join before each chunk. A burst starts
  answering one after another, and people already receiving text keep
  receiving it.
- The engine uses FP16 KV, exact batch mode and no drafts. The logits of
  sampled requests stay on the GPU, where the CUDA nucleus sampler reads them.
  Nonfinal chunks consume no random draws.

This is an evaluation recipe. Validate the target GPU, output quality and
latency before routing customer traffic. No production qualification or
performance result is implied by the host tests.


## Operating and validating a candidate

All three GPU checks run on a dedicated machine before the service starts.
Use new evidence directories and retain failed attempts. Stop on a failed
command. Setup, host tests and successful CUDA compilation alone do not
qualify a release.

- Parity checks 256 greedy token IDs per prompt at the same 4,096-token
  context and 128 allocated slots as serving. The diagnostic uses eight
  prompts and compares each output with its isolated reference.
- Acceptance cold-starts exact, stock, paired, tiles and quad, then restarts
  exact for rollback. It checks eight fixed 1,024-token prompts with 256
  generated tokens, mixed sampling, streaming, readiness and drain.
  Review the individual logs and drift.json. Any text mismatch fails.
- Qualification checks 3,136 CUDA samples against a CPU reference and runs
  three bursts each at 8, 32, 64 and 128 clients. Each request uses 1,024
  input tokens and 256 forced output tokens. A missed active-slot target,
  output drift, incorrect token counts or missing visible text fails the
  check. The five-second p99 first-text target is diagnostic. Compare blank
  responses on the identical prompt and generation settings with native
  PrismML before attributing a cause. A response consisting entirely of
  whitespace or Unicode replacement characters has no usable text.
  The stress prompts repeat one token ID per client, from 128 IDs that each
  decode to visible text. The summary reports replacement-only responses
  separately. Never infer natural-language quality from these prompts. Keep
  the raw rows. Small bursts measure the worst request at p99. These checks
  do not establish real-traffic quality, multi-hour reliability or
  performance relative to another server.

The default command runs tiles, which reads two prompts together when they
are at the same position and uses launch dimensions tuned for reading on a
B300. Pass stock, exact, paired or quad for another profile. All profiles
share one compiled library. Stock disables exact batch mode, exact reads one
prompt at a time, paired reads two and quad up to four, all with the untuned
launch dimensions. These modes do not promise binary equivalence with earlier
builds.

For supervised serving, set BONSAI_PORT if port 8000 is occupied. Keep
/admin/drain private. Route requests only after GET /ready returns 200.
It reports mode, process ID, queue depth, active slots and completed count.
GET /health checks engine liveness. Remove the instance from routing before
POST /admin/drain. Expect HTTP 503 on /ready and new completions after
drain starts. Wait for a successful drain with zero in-flight requests before
stopping the process. A timeout or unhealthy engine requires investigation.
Keep a known-good installation and its model digest available for rollback.
Restart it on the same port and verify readiness and smoke results before
restoring traffic. Do not route traffic to this candidate without independent
quality, reliability and operational review.
