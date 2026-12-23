// Included inside Engine. Only the accepted draft needs a catch-up row.
// Its input is the hidden state *before* that draft, not the bonus state.
void pair_fill_accepted(int n, const int* draft, const int* verified,
                        const int* slots, const int* pos) {
    int indices[pair_width], tokens[pair_width], count = 0;
    for (int i = 0; i < n; ++i) {
        if (draft[i] != verified[2*i]) continue;
        indices[count] = i;
        tokens[count++] = draft[i];
    }
    if (!count) return;
    if (count == 1) {
        const int i = indices[0];
        pair_fill(slots[i], hlast + 2*i*D_MODEL, draft+i, 1, pos[i]+1);
        return;
    }
    // Proposal scratch is dead after verification. Pack only live rows.
    for (int j = 0; j < count; ++j)
        pair_copy(pair_work + j*D_MODEL, hlast + 2*indices[j]*D_MODEL);
    const float* kv = mtp_project_kv(pair_work, tokens, count, nullptr);
    for (int j = 0; j < count; ++j) {
        const int i = indices[j];
        pair_store_kv(kv + j*2048, slots[i], pos[i]+1);
    }
}
