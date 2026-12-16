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
