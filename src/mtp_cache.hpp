// Included inside Engine. Only the single-stream cache needs physical
// pages on demand. Batch MTP slots already own their entire KV range.
void mtp_catchup(const float* h, const int* ids, int n, int pos, const unsigned char* rows = nullptr) {
    if (n <= 0) return;
    kv_ensure(pos + n);
    mtp_catchup_into(h, ids, n, pos, rows, mtp.kc, mtp.vc);
}

void pair_fill(int s, const float* h, const int* ids, int n, int pos) {
    if (n <= 0) return;
    const size_t off = s * kv_bytes() / sizeof(half);
    mtp_catchup_into(h, ids, n, pos, nullptr, pair_k + off, pair_v + off);
}
