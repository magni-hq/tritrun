<div align="center">

<img src="assets/hero.svg" alt="tritrun" width="100%">

# 🌳 tritrun

**A Ternary Bonsai engine, up to 1.68× faster than PrismML's.**

![model: Ternary-Bonsai-2.5-27B](https://img.shields.io/badge/model-Ternary--Bonsai--2.5--27B-6f42c1) ![format: PTQ1_0 GGUF](https://img.shields.io/badge/format-PTQ1__0%20GGUF-blue) ![GPU: T4 · L4 · A10 · RTX 5090](https://img.shields.io/badge/GPU-T4%20%C2%B7%20L4%20%C2%B7%20A10%20%C2%B7%20RTX%205090-76b900) ![context: tested to 64K](https://img.shields.io/badge/context-tested%20to%2064K-56627a)

[📈 Results](#results) · [⏩ How fast is prefill?](#prefill) · [📏 Long context](#long-context) · [💾 How much memory?](#memory) · [🧩 How it works](#how-it-works) · [🎯 Accuracy](#accuracy) · [🚀 Quick start](#quick-start) · [⚠️ Honest caveats](#caveats) · [🗺️ Repo map](#repo-map)

</div>

---

tritrun is a standalone CUDA inference engine for PrismML's
[Ternary-Bonsai-2.5-27B](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF) in its PTQ1_0 GGUF: weights of -1, 0 and +1, about 6 GB in all, so a
27B model fits on a 16 GB T4. It is aimed at the small and mid-range cards where decode is limited by memory bandwidth, and it
is compared with PrismML's own llama.cpp fork, the only other engine that runs this file on NVIDIA, at the fork's best settings.

[![Launch video: the title over one bonsai, which clones into two that slide apart, PrismML's fork on the left and tritrun on the right, on one RTX 5090; each opens a blossom per token at its measured rate in real time, and after 5 seconds the fork has 1,280 and tritrun 2,156, 1.68× faster. Then a block of 128 ternary weights, +1 standing, 0 flat and -1 sunk, is read once and four tokens light together; the camera pulls back to the 64 layers a step reads; it ends on the two crowns, tritrun's extra blossoms in blue](assets/launch-poster.jpg)](assets/launch.mp4)

*Launch video (26 s, with sound). Click to play. The 128-weight block, the 64 layers and the two decode rates are the real ones, and the race runs in real time at each engine's average rate. The bonsai, the trit values and the pace of the explainer shots are illustrative. Made with [`media/edit.py`](media/edit.py) from [`media/film_bonsai.py`](media/film_bonsai.py) and [`media/film.py`](media/film.py).*

<p align="center"><img src="assets/against.gif" width="720" alt="Two bonsai on one RTX 5090 open a blossom per token: the PrismML llama.cpp fork at 256.1 tokens per second and tritrun at 431.3, reaching 1,280 and 2,156 tokens after 5 seconds"></p>

*Decode with MTP drafts on an RTX 5090 (each engine with up to 3 drafts per round at its best setting), in real time at each engine's measured average rate.*

**What is new in this release:** MTP drafting that picks its draft count from measured round times and verifies a second-choice
draft next to the chain (a draft-tree leaf); prefill 1.75× to 1.98× the fork's speed at 512 tokens; a K/V cache that is
mapped as the context fills and stored in 8 bits above 8,192 tokens, so peak VRAM stays below the fork's at every tested context; and
contexts up to the model's trained length (tested to 64K tokens), where decode stays ahead of the fork.

<a id="results"></a>

## 📈 Results

The fork is `prism-b12178-03ec600` with flash attention, FP16 KV, 4096 context and one slot. Each fork figure is its best
setting among those tried: `-ub 512` and `-ub 64`, and MTP with up to 3 drafts at cut-off 0.1 and 0. tritrun's MTP figure is its
default: it chooses between 0 and 3 drafts per round (and at most one leaf) from what it has measured. Both engines ran in the
same container on the same GPU with the same prompt token ids. Decode is 4 short prompts, greedy, 200 new tokens, the better of
2 repetitions. VRAM is peak `nvidia-smi` memory against the fork at `-ub 64`, its leanest setting.

**Decode, tokens per second (higher is better), context 4,096**

| GPU | Plain, fork | Plain, tritrun | Gain | MTP, fork | MTP, tritrun | Gain | tritrun tokens / round | MTP VRAM MiB, fork | MTP VRAM MiB, tritrun |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| T4 | 33.4 | 37.8 | +13% | 47.4 | 60.9 | +28% | 2.30 | 6,738 | 6,474 |
| L4 | 36.1 | 39.8 | +10% | 63.6 | 80.4 | +27% | 2.86 | 6,848 | 6,604 |
| A10 | 61.4 | 69.8 | +14% | 99.7 | 128.4 | +29% | 2.85 | 6,909 | 6,631 |
| RTX 5090 | 173.3 | 234.1 | +35% | 256.1 | 431.3 | +68% | 2.83 | 7,254 | 6,694 |

<sub>Source: `results/release.json`</sub>

<p align="center"><img src="assets/mtp.svg" alt="Decode with MTP drafts" width="100%"></p>

<p align="center"><img src="assets/plain.svg" alt="Plain decode" width="100%"></p>

Full conditions, machine-to-machine spread and the logs behind each figure: [docs/benchmarks.md](docs/benchmarks.md).

<a id="prefill"></a>

## ⏩ How fast is prefill?

Real text, best of 3. Ours is the wall time of the whole prefill plus the first token, and the fork's is its own
`prompt_per_second` at its default batch size. The first generated token agreed in every case.

**Prefill, tokens per second (higher is better)**

| GPU | 64, fork | 64, tritrun | 512, fork | 512, tritrun | 2,048, fork | 2,048, tritrun | Gain at 2,048 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| T4 | 201 | 579 | 321 | 635 | 329 | 622 | +89% |
| L4 | 371 | 1,140 | 769 | 1,343 | 799 | 1,328 | +66% |
| A10 | 514 | 1,428 | 918 | 1,646 | 950 | 1,614 | +70% |
| RTX 5090 | 437 | 5,104 | 3,380 | 6,260 | 3,636 | 6,172 | +70% |

<sub>Source: `results/release.json`</sub>

At 64 tokens the fork's figure includes a fixed cost per request that dominates such a short prompt, so that column says
little about either engine's matmuls.

<a id="long-context"></a>

## 📏 Long context

`--ctx` now goes up to the model's trained context (the default stays 4,096). Up to 8,192 the K/V cache is FP16, bit for bit as
before; above it, it is stored in 8 bits by default (int8 with one FP16 scale per 32 values, as the fork's `q8_0`), which about halves
what attention reads. The cache is reserved up front but mapped 4,096 positions at a time as the context fills.

Plain decode is compared at the same depth on the same machine: tritrun with a prompt of that length (the context set to it
plus 256), the fork with `llama-bench` (`-d`, 64 tokens generated) and each of its K/V types. The fork has no MTP figure here
because `llama-bench` does not run speculative decoding. Peaks are with the context filled.

**Decode at long context, tokens per second (higher is better)**

| GPU | Context | Plain, fork F16 KV | Plain, fork q8_0 KV | Plain, tritrun | Gain | MTP, tritrun | tritrun KV | Plain peak MiB, fork q8_0 | Plain peak MiB, tritrun |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| T4 | 4K | 27.6 | 26.1 | 34.0 | +23% | 54.4 | FP16 | 6,420 | 6,058 |
| T4 | 16K | 26.9 | 20.1 | 30.8 | +15% | 51.6 | 8-bit | 6,840 | 6,314 |
| T4 | 32K | 24.2 | 14.5 | 27.8 | +15% | 49.0 | 8-bit | 7,374 | 6,826 |
| L4 | 4K | 34.9 | 35.0 | 38.2 | +9% | 88.5 | FP16 | 6,521 | 6,113 |
| L4 | 16K | 31.0 | 32.9 | 36.6 | +11% | 85.0 | 8-bit | 6,941 | 6,369 |
| L4 | 32K | 27.9 | 30.4 | 34.1 | +12% | 75.7 | 8-bit | 7,475 | 6,881 |
| A10 | 4K | 62.4 | 61.4 | 69.2 | +11% | 155.3 | FP16 | 6,591 | 6,149 |
| A10 | 16K | 56.9 | 55.9 | 66.3 | +16% | 148.9 | 8-bit | 7,011 | 6,405 |
| A10 | 32K | 50.9 | 49.8 | 61.9 | +22% | 132.5 | 8-bit | 7,545 | 6,917 |
| RTX 5090 | 4K | 165.9 | 158.9 | 222.1 | +34% | 465.0 | FP16 | 6,932 | 6,292 |
| RTX 5090 | 16K | 148.1 | 151.4 | 210.7 | +39% | 451.3 | 8-bit | 7,352 | 6,548 |
| RTX 5090 | 32K | 134.3 | 143.6 | 196.5 | +37% | 402.5 | 8-bit | 7,886 | 7,060 |
| RTX 5090 | 64K | 116.3 | 127.9 | 173.3 | +36% | 357.3 | 8-bit | 8,980 | 8,148 |

<sub>Source: `results/release.json`</sub>

<p align="center"><img src="assets/longctx.svg" alt="Plain decode at long context, RTX 5090" width="100%"></p>

<a id="memory"></a>

## 💾 How much memory?

Peak VRAM, both engines on one machine per card (`bench/vram.py`: load, a 2,048-token prefill, 4 chat prompts of 200 tokens,
then 2,048 + 64), with the context set but not filled; the fork with F16 KV.

**Peak VRAM by context, MiB (lower is better)**

| GPU | Context | Plain, fork | Plain, tritrun | MTP, fork | MTP, tritrun | MTP saving |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| T4 | 4K | 6,170 | 5,994 | 6,996 | 6,474 | 522 |
| T4 | 8K | 6,430 | 5,994 | 7,276 | 6,474 | 802 |
| T4 | 32K | 7,990 | 6,058 | 8,932 | 6,542 | 2,390 |
| L4 | 4K | 6,279 | 6,047 | 7,095 | 6,605 | 490 |
| L4 | 8K | 6,539 | 6,047 | 7,375 | 6,605 | 770 |
| L4 | 32K | 8,099 | 6,111 | 9,031 | 6,675 | 2,356 |
| A10 | 4K | 6,355 | 6,085 | 7,179 | 6,643 | 536 |
| A10 | 8K | 6,615 | 6,085 | 7,451 | 6,643 | 808 |
| A10 | 32K | 8,175 | 6,149 | 9,107 | 6,713 | 2,394 |
| RTX 5090 | 4K | 6,708 | 6,228 | 7,544 | 6,692 | 852 |
| RTX 5090 | 8K | 6,968 | 6,228 | 7,824 | 6,692 | 1,132 |
| RTX 5090 | 32K | 8,528 | 6,292 | 9,480 | 6,760 | 2,720 |

<sub>Source: `results/release.json`</sub>

<p align="center"><img src="assets/vramctx.svg" alt="Peak VRAM with MTP, RTX 5090" width="100%"></p>

- ✅ **Decode:** faster on every card, 10% to 35% plain and 27% to 68% with MTP (1.68× on the RTX 5090), where one read of the weights serves every draft.
- ✅ **Prefill:** 1.75× to 1.98× the fork's speed at 512 tokens and 1.66× to 1.89× at 2,048, on every card.
- ✅ **Long context:** plain decode 9% to 39% faster than the fork at its better K/V type, at every tested depth; on the RTX 5090 at 64K tokens 173 tok/s plain and 357 with MTP, against the fork's 128 plain.
- ✅ **Memory:** below the fork at every tested context, by 176 MiB to 2,236 MiB plain and 490 MiB to 2,720 MiB with MTP; at 64K on the RTX 5090, 8,734 MiB with MTP on against the fork's 8,980 plain with `q8_0` KV.
- 🧪 **Not measured:** H100, B200, consumer RTX 30 and 40 series, contexts over 64K, the fork's MTP at long context, thinking mode.

<a id="how-it-works"></a>

## 🧩 How it works

* **Decode.** Each 128-weight block is decoded once per row and dotted with the int8 activations of every
  token in the step (`dp4a`; from 5 tokens, or 3 on the RTX 5090, the INT8 tensor-core instruction), so one read of
  the weights serves several tokens. A 4-token step costs 1.15x (L4) to 1.4x (T4) a 1-token step, which is where the
  MTP gain comes from. Matmul blocks are small (256 or 512 rows) with shared memory sized per launch, so many fit on
  an SM at once.
* **Few launches.** The RMS norm factor is a scalar, so it is applied to the matmul output; that lets one kernel
  do the residual add, sum of squares, Hadamard transform and quantisation. Each step width is replayed as one CUDA
  graph (the position is read from device memory, so the graph is reused), and every graph is captured at load.
* **Column partials.** Matmuls split their columns into partitions so every SM has work, and the next kernel adds
  the partial rows. On cards with 128 or more SMs a block computes four partitions and writes their sum, so fewer
  partial rows are left to add; the result is bit-identical across step widths either way.
* **Choosing the drafts.** The MTP head proposes up to `--drafts` tokens per round. The engine times the rounds it
  runs with each draft count, per context length, and counts how often each draft position is accepted, then runs the
  count with the most expected tokens per second, including none. The runner-up of a draft position comes free from
  the same logits, so it can be verified in the same step as a leaf beside the chain (one leaf at most, from sm_80 and
  below 8K positions): when the chain fails at that position and the runner-up was right, the leaf's token is kept and
  the round still ends one token further. Every leaf row is bit-identical to a 1-token step.
* **Rollback.** Rejected drafts are undone by replaying recorded layer inputs from a checkpoint of the
  recurrent state, rather than keeping one state snapshot per token; an accepted leaf's recorded inputs are moved into
  the chain's place first.
* **Prefill.** Steps of more than 8 tokens decode 128 rows of trits into shared memory and evaluate them
  against up to 128 tokens with the INT8 tensor-core instruction (`mma.sync`; m8n8k16 on Turing, m16n8k32 on
  Ampere and later). A warp owns 64 rows x 32 tokens and each fragment is one wide load. Activations of these steps
  carry one scale per 128 values, so a group's four sub-blocks add up in the integer accumulator, and the gate and up
  matrices apply SiLU in their epilogue. Attention puts the six query heads of a K/V head in one block (three on T4)
  with an online softmax, so in a 128-token step each key and value is read by 8 blocks instead of 48 (16 on T4).
* **Long context.** Attention of decode steps is split over the context so every SM has a share, and runs on FP16
  tensor cores at about FP32 accuracy (queries and probabilities are split into a high and a low FP16 part; with the
  8-bit cache, whose own error is far larger, a single FP16 part); the MTP head attends through the same kernel. Above
  a context of 8,192 the K/V cache is stored as int8 with one FP16 scale per 32 values: 34 KB per position instead of
  64, dequantised into shared memory on the way in.
* **Memory.** The K/V cache is reserved as address space and mapped 4,096 positions at a time as the context fills, so
  a large `--ctx` costs nothing until it is used (a context of 4,096 or less or not a multiple of 4,096, `TR_KV_FULL=1`, or
  Windows: allocated whole). Token embeddings and the draft head's embedding rows stay in host memory, and weights sit in one
  exactly sized allocation.

The weights themselves do not compress further: the trits are uniformly distributed (1.585 bits of entropy).

<p align="center"><img src="assets/step.svg" alt="One decode step with drafts" width="100%"></p>

<p align="center"><img src="assets/inside.gif" alt="One block of 128 ternary weights, +1 standing, 0 flat and -1 sunk, is read once by a sweep, and four tokens light together: one token and three drafts" width="720"></p>

<a id="accuracy"></a>

## 🎯 Accuracy

Same model file, against the fork and against a control: the fork at another batch size (`-ub 64`), which shows how far its
own rounding moves the results. Prompts use the fork's chat template with thinking off and the fork's tokenizer, so both
engines get identical ids. Perplexity is this release (`results/integrate3.log`, `results/release3.log`); MMLU and GSM8K were
measured on the first release (`results/quality_current.log`) and not re-run.

| Test | Fork | Control | tritrun | GPU |
|---|---:|---:|---:|---|
| WikiText-2 perplexity, 10,200 tokens | 9.7154 | 9.7145 | 9.7163 | T4 |
| | 9.7147 | 9.7167 | 9.7126 | L4 |
| | 9.7161 | 9.7170 | 9.7138 | A10 |
| | 9.7107 | 9.7167 | 9.7175 | RTX 5090 |
| MMLU, 1,000 questions, correct (first release) | 777 | 778 / 776 | 778 | A10 |
| | 777 | 776 / 779 | 778 | RTX 5090 |
| GSM8K, 300 questions, correct (first release) | 282 | 283 | 280 | A10 |
| | 282 | 282 | 284 | RTX 5090 |

- 🟰 **Level with the fork:** median KL 9e-5 on every card (control 9e-5), top-1 agreement 99.3 to 99.4% (control 99.3 to 99.5%). On the RTX 5090 tritrun is 0.0068 above the fork at its default batch size, 1.7 standard errors, but the fork itself moves 0.0060 at `-ub 64`, and tritrun is 0.0008 from that control.
- ✅ **Exact where it should be:** steps of 1, 2, 4 and 8 tokens and draft-tree leaf rows give bit-identical logits, repeated runs are bit-identical, and speculative output equals plain greedy output, on all four cards, with either K/V cache format.
- 🟰 **8-bit K/V cache** (A10, 4,096-token windows, the format forced): perplexity 11.5576, against 11.5638 with tritrun's FP16 cache and the fork's 11.5562 (F16) and 11.5729 (`q8_0`); median KL 1.16e-4 against 1.05e-4.
- 🟰 **Long prompts:** 31 or 32 of 32 teacher-forced tokens agree with the fork after 300- and 1,000-token prompts; most of the 31s are on prompts where the fork's own output changes with its batch size.
- 🧪 **Not shown:** accuracy differences of about a point or less on these samples, thinking mode, other samplers, MMLU and GSM8K on T4 and L4 or on this release.

Every check, the earlier builds' tables and the outlier analysis: [docs/validation.md](docs/validation.md).

<a id="quick-start"></a>

## 🚀 Quick start

**Linux, an NVIDIA GPU (Turing or newer), CUDA 12 (12.8 or newer for RTX 50-series), Python 3.10+**

```bash
pip install -r requirements.txt
hf download prism-ml/Ternary-Bonsai-2.5-27B-GGUF Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf --local-dir .
bash build.sh
python -m tritrun.cli Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf "Write a haiku about autumn." --drafts 3
```

<a id="caveats"></a>

## ⚠️ Honest caveats

- `--drafts` is the most drafts per round (default 3; 0 is plain decode); the engine picks fewer when they do not pay. The prompt goes through a minimal ChatML template, not the full template in the GGUF (no tools, no reasoning controls).
- Greedy only, one sequence, text only, no server. Linux and NVIDIA only.
- Contexts were tested to 64K tokens on the RTX 5090 and 32K on T4, L4 and A10. Above 8,192 the K/V cache is 8-bit by default (`TR_KV8=0` forces FP16, `TR_KV8=1` forces 8 bits); its accuracy was checked on A10 at 4,096-token windows and with prompts up to 12,000 tokens ([details](docs/validation.md)).
- With MTP on, loading takes 0.07 to 0.38 s longer than before, because every decode graph is now captured at load.
- Draft-tree leaves are off on T4 (sm_75) and beyond 8K positions, where a leaf costs more than it keeps. On the T4 the engine also drafts less: 2.3 tokens per round against 2.8 to 2.9 on the other cards.
- The final numbers come from one machine per card, and machines of one type differ by several percent ([details](docs/benchmarks.md)).
- `build.sh` (the multi-architecture build) was run on an RTX 5090 machine with CUDA 12.8 and produced code for sm_75 to sm_120. The benchmarks compile one architecture at a time with the same flags. B200 (sm_100) and H100 were not tested.

<a id="repo-map"></a>

## 🗺️ Repo map

| Path | What it is |
|---|---|
| `src/` | the CUDA engine and the GGUF reader |
| `tritrun/` | Python package and command line |
| `bench/` | Modal harnesses for speed, correctness and quality (bench/vast runs them on a rented machine) |
| `results/` | raw logs; release.json is what this page reads |
| `tools/release_numbers.py` | raw logs to release.json |
| `docs/` | benchmarks and validation in full |
| `media/` | the launch video: two Blender films, the music and the edit |

---

<div align="center"><sub>Built at Magni.</sub></div>

### Exact batched decode

With `TR_BATCH_EXACT=1` on B300 (SM 10.3), default row tiling pairs
eight-row tiles at multiples of 16 and widths 9–15 and 25–127. The engine
packs activations into MMA windows at widths 8 through 16 and 25 through 128.
It zero-fills unused rows in the last window. At widths 8, 32, 64 and 128, selected projections use a
fixed shape when the full partition fits in the activation window.
These paths preserve 32-element scales and partition
reduction order. Single-stream prompt chunks use the original prefill path.
Set `TR_MMA_TILES=1` to disable pairing and packing or `TR_MMA_TILES=2`
for aligned pairing alone on SM 9.0 or 10.3. Experimental builds with
`-DTR_PACK_TEST` also enable testing on SM 7.5, 8.6, 8.9 and 12.0.

When multiple rows belong to the same slot, the default step keeps them
together as one prompt chunk. Chunk size can affect rounding and the next
token. Keep the same chunk boundaries when comparing to isolated prefill.

For consecutive decode tokens in one slot, pass `tokenwise=True` to
`batch_step`, `batch_step_logits`, `batch_step_with_logits` or
`batch_step_with_logit_row`. The last method returns all greedy IDs and
one score vector. Older libraries with tokenwise support may copy all
rows before selecting one. Each method uses
the decode grid for the whole call, including repeated slots. It requires
`TR_BATCH_EXACT=1` and an available decode grid. Leave `TR_BATCH_WIDE`
unset. The option applies to one call and leaves `batch_prefill` unchanged.
Run `PYTHONPATH=. TR_BATCH_EXACT=1 python3 bench/tokenwise.py MODEL`
to compare greedy IDs and logit bits with one-token calls.

Run `PYTHONPATH=. TR_BATCH_EXACT=1 python3 bench/paired_grid.py MODEL`
with `TR_MMA_TILES` unset to check both launch counters, native greedy IDs
and bitwise logits against individual streams at widths 8–128. The check
uses positions 0–2 with 1,536 context slots per stream by default.
Append `--slots 32 --ctx 128` for a smaller allocation covering widths
8–32. Neither run verifies long-context generation.
