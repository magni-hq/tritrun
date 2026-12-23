// Included inside Engine. Caller groups streams by remaining output budget.
int pair_step(int B, const int* ids, const int* slots, const int* pos, int* rows, int* counts, int depth = 1) {
    if (depth < 1 || depth > 3) return -1;
    const int width = depth + 1;
    if (!ids || !slots || !pos || !rows || !counts || B < 1 || B > (int) lengths.size() || !pair_hidden) return -1;
    bool seen[KMAX] = {};
    for (int i = 0; i < B; ++i) {
        int s = slots[i];
        if (s < 0 || s >= (int) lengths.size() || seen[s] || pos[i] < 1 || pos[i] > ctx - width ||
            lengths[s] != pos[i] || pair_lengths[s] != pos[i] || ids[i] < 0 || ids[i] >= n_vocab) return -1;
        seen[s] = true;
    }
    while (B) {
        const int n = std::min(B, chain_streams(width));
        int t[KMAX], ss[KMAX], pp[KMAX], end = 0;
        const int tile = proposal_streams(width);
        for (int offset = 0; offset < n; offset += tile) {
            const int group = std::min(n-offset, tile);
            int cur[KLOG], at[KLOG], draft[KLOG];
            for (int i = 0; i < group; ++i) {
                t[(offset+i)*width] = cur[i] = ids[offset+i];
                at[i] = pos[offset+i];
                end = std::max(end, pos[offset+i]+width);
                for (int j = 0; j < width; ++j) {
                    ss[(offset+i)*width+j] = slots[offset+i];
                    pp[(offset+i)*width+j] = pos[offset+i]+j;
                }
            }
            for (int d = 1; d <= depth; ++d) {
                pair_propose(group, cur, slots+offset, at, draft, d < depth);
                for (int i = 0; i < group; ++i) {
                    t[(offset+i)*width+d] = cur[i] = draft[i];
                    ++at[i];
                }
            }
        }
        verify_width = width;
        verifying_pairs = true;
        batch_forward(width*n, t, ss, pp, rows, nullptr, end, false, false);
        verifying_pairs = false;
        for (int i = 0; i < n; ++i) {
            const int s = slots[i], base = width*i;
            int accepted = 0;
            while (accepted < depth && t[base+accepted+1] == rows[base+accepted]) ++accepted;
            counts[i] = 1 + accepted;
            if (accepted)
                pair_fill(s, hlast + base*D_MODEL, t+base+1, accepted, pos[i]+1);
            if (accepted < depth) {
                std::fill(rows+base+counts[i], rows+base+width, -1);
                const int index = i*depth + accepted;
                for (size_t j = 0; j < batch_layers.size(); ++j) if (float* p = pair_backup[j]) {
                    auto& l = batch_layers[j];
                    pair_copy(l.conv[0] + s*conv_words, p + index*conv_words, conv_words);
                    pair_copy(l.gdn[0] + s*state_words, p + prefix_capacity*conv_words + index*state_words, state_words);
                }
            }
            pair_copy(pair_hidden + s*D_MODEL, hlast + (base+accepted)*D_MODEL);
            lengths[s] = pair_lengths[s] = pos[i] + counts[i];
        }
        B -= n; ids += n; slots += n; pos += n; rows += width*n; counts += n;
    }
    sync();
    return 0;
}
