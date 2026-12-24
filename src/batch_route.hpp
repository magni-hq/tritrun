// Included inside Engine. Routing must use the same settings as scratch sizing,
// even when another engine loads before this one takes its first step.
bool exact_grid = false;
bool batch_wide = false;

void configure_batch_route() {
    const char* exact = getenv("TR_BATCH_EXACT");
    const char* wide = getenv("TR_BATCH_WIDE");
    batch_wide = wide && atoi(wide) == 1;
    exact_grid = exact && atoi(exact) == 1 && !batch_wide && mma_ok(8);
}

// Prompt runs use the single-sequence workspace. Only wide steps and
// exact grids (including larger chain verification) can exceed eight rows
// in the batched attention kernels.
int batch_attention_rows() const {
    return batch_wide || exact_grid ? kmax : 8;
}

int batch_step(int K, const int* tokens, const int* slots, const int* positions,
               int* next, float* logits, bool last_only = false) {
    if (!tokens || !slots || !positions || !next || K < 1 || K > 128 || K > kmax) return -1;
    auto updated = lengths;
    const int end = plan_rows(K, tokens, slots, positions, n_vocab, ctx, updated);
    if (end < 0) return -1;
    // Validate the full request before advancing even the first tile. Wide
    // projections can round differently from isolated greedy generation.
    // Keep prompt-only prefill on the original path used by generate().
    if (!batch_wide && !last_only) {
        for (int i = 0; i < K; ) {
            const int n = stream_tile(slots + i, K - i, batch_attention_rows());
            const int limit = 1 + *std::max_element(positions + i, positions + i + n);
            batch_forward(n, tokens + i, slots + i, positions + i, next + i,
                          logits ? logits + (size_t) i * n_vocab : nullptr,
                          limit, n > 1 && slots[i] == slots[i+1], false);
            i += n;
        }
    } else {
        batch_forward(K, tokens, slots, positions, next, logits, end, last_only, last_only);
    }
    lengths.swap(updated);
    if (!pair_lengths.empty()) for (int i = 0; i < K; ++i) pair_lengths[slots[i]] = 0;
    return 0;
}
