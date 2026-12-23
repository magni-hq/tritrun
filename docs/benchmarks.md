# Benchmarks

The full conditions behind the README's speed and memory tables. `tools/release_numbers.py` reads the logs named here and
writes `results/release.json`, which the README and the launch video read.

Fork: `prism-b12178-03ec600`, flash attention, one slot. Each card's figures come from one machine, with both engines in the
same container, alternating, on the same prompt token ids. T4, L4 and A10: Modal, CUDA 12.4 (the A10 of the decode, prefill
and long-context runs reports as `NVIDIA A10`; the VRAM table's as `A10G`). RTX 5090: a rented machine, CUDA 12.8, 600 W
limit. Logs: `results/release3.log` (decode, prefill, long context) and `results/integrate3.log` (VRAM by context, gates,
load time, and the A/B against the previous release).

## Decode and VRAM

Context 4,096. 4 short raw prompts, greedy, 200 new tokens, decode time only, the better of 2 repetitions. The fork column is
its best setting among those tried: plain GGUF for plain decode, `-ub 512` and `-ub 64`, and MTP with up to 3 drafts at
cut-off 0.1 and 0. tritrun runs its default: adaptive drafting with at most 3 drafts per round and at most one draft-tree
leaf. Tokens per round is 1 plus the drafts (or leaf) accepted, averaged over rounds.

| GPU | Plain tok/s, fork / ours | MTP tok/s, fork / ours | tokens / round | Plain VRAM MiB, fork `-ub 64` / ours | MTP VRAM MiB, fork `-ub 64` / ours |
|---|---|---|---:|---|---|
| T4 | 33.4 / **37.8 (+13%)** | 47.4 / **60.9 (+28%)** | 2.30 | 6038 / **5994** | 6738 / **6474** (-4%) |
| L4 | 36.1 / **39.8 (+10%)** | 63.6 / **80.4 (+27%)** | 2.86 | 6140 / **6046** | 6848 / **6604** (-4%) |
| A10 | 61.4 / **69.8 (+14%)** | 99.7 / **128.4 (+29%)** | 2.85 | 6193 / **6073** | 6909 / **6631** (-4%) |
| RTX 5090 | 173.3 / **234.1 (+35%)** | 256.1 / **431.3 (+68%)** | 2.83 | 6530 / **6228** | 7254 / **6694** (-8%) |

Machines of one type differ by several percent: the previous release's RTX 5090 gave the fork 161.8 plain and 241.4 with MTP,
and the same source of tritrun reached 475 tok/s with MTP on the 3 raw prompts of `bench/spec_test.py` (453.5 on its 12
chat prompts) on another 5090 (`results/integrate3.log`). On the T4 there are no leaves (sm_75), and the controller, which
picks the draft count from measured round times, drafts less there: 2.3 tokens per round. VRAM is peak `nvidia-smi` memory; at the fork's default `-ub 512` its figures are
about 136 MiB higher in plain mode and 240 MiB higher with MTP.

Against the previous public release (`results/paired_graphs.log`, `results/rtx5090_graphs.log`, other machines), tritrun's MTP
decode went from 60.1 to 60.9 (T4), 73.7 to 80.4 (L4), 112.7 to 128.4 (A10) and 323.6 to 431.3 tok/s (RTX 5090).

## Prefill

Real text, best of 3, tok/s, context 4,096, MTP off. Ours is the wall time of the whole prefill plus the first token; the
fork's is its own `prompt_per_second` at its default batch size. The first generated token agreed in every case. Wide steps
handle up to 128 tokens.

| GPU | 64 tokens, fork / ours | 512 tokens, fork / ours | 2048 tokens, fork / ours |
|---|---|---|---|
| T4 | 201 / **579** | 321 / **635 (1.98x)** | 329 / **622 (1.89x)** |
| L4 | 371 / **1140** | 769 / **1343 (1.75x)** | 799 / **1328 (1.66x)** |
| A10 | 514 / **1428** | 918 / **1646 (1.79x)** | 950 / **1614 (1.70x)** |
| RTX 5090 | 437 / **5104** | 3380 / **6260 (1.85x)** | 3636 / **6172 (1.70x)** |

At 64 tokens the fork's per-request overhead dominates its figure. With MTP on, both engines prefill a few percent slower
(the same log has those rows). On the A10G of `results/integrate3.log` the fork reached 1076 and 1127 tok/s at 512 and 2048
tokens and tritrun 1455 and 1437: the A10G's tensor rate is half the A10's, which narrows the gap there to 1.35x and 1.28x.

## Long context

Plain decode at a depth of L tokens, both engines on one machine per card. Ours: `bench/mvm_steps.py --longs`, a prompt of
L tokens (the decode prompts repeated), context L + 256, then 64 decoded tokens, decode-only tok/s, the median of 2 rounds;
MTP is the adaptive default. Fork: `llama-bench -d L -n 64 -r 2 -fa 1` with F16 and with `q8_0` K/V (`bench/fork_long.py`);
`llama-bench` has no speculative decoding, so the fork has no MTP figure here. The gain is against the fork's faster K/V type.
tritrun uses 8-bit K/V from 16K up and FP16 at 4K; its peaks are with the context filled.

| GPU | Context | Plain, fork F16 / q8_0 KV | Plain, ours | MTP, ours | Peak MiB, fork F16 / q8_0 (plain) | Peak MiB, ours plain / MTP |
|---|---:|---|---|---:|---|---|
| T4 | 4K | 27.6 / 26.1 | **34.0 (+23%)** | 54.4 | 6546 / 6420 | 6058 / 6542 |
| T4 | 16K | 26.9 / 20.1 | **30.8 (+15%)** | 51.6 | 7326 / 6840 | 6314 / 6814 |
| T4 | 32K | 24.2 / 14.5 | **27.8 (+15%)** | 49.0 | 8318 / 7374 | 6826 / 7358 |
| L4 | 4K | 34.9 / 35.0 | **38.2 (+9%)** | 88.5 | 6647 / 6521 | 6113 / 6675 |
| L4 | 16K | 31.0 / 32.9 | **36.6 (+11%)** | 85.0 | 7427 / 6941 | 6369 / 6947 |
| L4 | 32K | 27.9 / 30.4 | **34.1 (+12%)** | 75.7 | 8419 / 7475 | 6881 / 7491 |
| A10 | 4K | 62.4 / 61.4 | **69.2 (+11%)** | 155.3 | 6717 / 6591 | 6149 / 6711 |
| A10 | 16K | 56.9 / 55.9 | **66.3 (+16%)** | 148.9 | 7497 / 7011 | 6405 / 6983 |
| A10 | 32K | 50.9 / 49.8 | **61.9 (+22%)** | 132.5 | 8489 / 7545 | 6917 / 7527 |
| RTX 5090 | 4K | 165.9 / 158.9 | **222.1 (+34%)** | 465.0 | 7058 / 6932 | 6292 / 6762 |
| RTX 5090 | 16K | 148.1 / 151.4 | **210.7 (+39%)** | 451.3 | 7838 / 7352 | 6548 / 7034 |
| RTX 5090 | 32K | 134.3 / 143.6 | **196.5 (+37%)** | 402.5 | 8830 / 7886 | 7060 / 7578 |
| RTX 5090 | 64K | 116.3 / 127.9 | **173.3 (+36%)** | 357.3 | 10860 / 8980 | 8148 / 8734 |

(32K is 32,000 tokens and 64K 64,000.) The T4 of this run was slower than the decode table's (plain 34.0 at 4K against 37.8
at short context, and the fork 27.6 against 33.4); both engines ran on it. The prompt is the decode prompts repeated, which the
draft head predicts well, so the MTP column may be optimistic for new text.

Against the engine before the 8-bit cache (main 66d7fd9, `results/integrate3.log`, another set of machines, same method),
the 8-bit default raised plain decode at 32K by 4.7% (T4) to 12.9% (L4), and at 64K on the RTX 5090 by 21% (MTP +24%). With
FP16 forced (`TR_KV8=0`) at 32K, MTP is 0.8% (L4) and 2.1% (T4) below that version: with every graph captured at load the
controller keeps a third draft that this repeated text rarely accepts. The default 8-bit path is above it on every card.

## Peak VRAM by context

`bench/vram.py`, both engines on one machine per card: load, a 2,048-token prefill (3 times), 4 chat prompts of 200 tokens,
then 2,048 + 64, with the context set to 4K, 8K or 32K but not filled. The fork: `llama-server -fa on -c <ctx>`, F16 K/V.

| GPU | Context | Plain, fork / ours | MTP, fork / ours |
|---|---:|---|---|
| T4 | 4K | 6170 / **5994** | 6996 / **6474** |
| T4 | 8K | 6430 / **5994** | 7276 / **6474** |
| T4 | 32K | 7990 / **6058** | 8932 / **6542** |
| L4 | 4K | 6279 / **6047** | 7095 / **6605** |
| L4 | 8K | 6539 / **6047** | 7375 / **6605** |
| L4 | 32K | 8099 / **6111** | 9031 / **6675** |
| A10 | 4K | 6355 / **6085** | 7179 / **6643** |
| A10 | 8K | 6615 / **6085** | 7451 / **6643** |
| A10 | 32K | 8175 / **6149** | 9107 / **6713** |
| RTX 5090 | 4K | 6708 / **6228** | 7544 / **6692** |
| RTX 5090 | 8K | 6968 / **6228** | 7824 / **6692** |
| RTX 5090 | 32K | 8528 / **6292** | 9480 / **6760** |

The K/V cache is mapped as the context fills, so an unfilled context costs little; with it filled, the long-context table
above applies (for example 7,358 MiB with MTP at 32K on the T4, against the fork's 7,374 plain with `q8_0` and 8,318 with
F16). The breakdown by buffer, a 6 GB fit test and the low-VRAM prefill mode are in `results/vram.log`.

## Load time

`tr_load` at context 4,096, a fresh process each time, median of 4 (`results/integrate3.log`), plain / MTP, previous version
-> this one: RTX 5090 2.69 / 2.93 -> 2.66 / 3.05 s, A10G 3.40 / 3.47 -> 3.27 / 3.85, L4 3.91 / 4.22 -> 3.89 / 4.46, T4 4.17 /
4.45 -> 4.17 / 4.52. MTP costs 0.07 to 0.38 s more than before because every decode graph is captured at load.

### Batched draft history during calibration

Run the following in separate processes with the same model and tokenized prompts.
Each run compares every generated token with isolated greedy generation.

```sh
for mode in 0 1; do
    TR_BATCH_PROBE_HISTORY=$mode PYTHONPATH=. python3 bench/batch_mtp_equal.py \
        "$model" "$traffic" 8 32 64 128 --depth 3 --adaptive --tokens 256
done
```

Mode 1 groups the draft cache updates after a plain calibration step. Mode 0
updates each slot separately and remains the default. The calibration timer
excludes this work, while total decode time includes it. Acceptance is the
number of accepted draft tokens divided by proposals, or null without proposals.
Adaptive decisions depend on timing, so compare proposal counts alongside time.
