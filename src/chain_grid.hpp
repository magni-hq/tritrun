// Included inside Engine. Larger target
// tiles require the exact projection grid and more rollback storage.
int verify_rows = 8, prefix_capacity = 6, proposal_capacity = 4;

int proposal_streams(int width) const {
    return proposal_capacity == 8 ? 8 : 8 / width;
}

int chain_streams(int width) const {
    return (verify_rows / 8) * (8 / width);
}

bool configure_chain_grid(const char* setting, int capacity, const char* proposals = nullptr) {
    int rows = 8;
    if (setting) {
        for (; rows <= KMAX; rows *= 2)
            if (!std::strcmp(setting, std::to_string(rows).c_str())) break;
        // Grouped prefill can raise KMAX, but verification uses mixed batch scratch.
        if (rows > 128) return false;
        if (rows > KMAX || rows > kmax || (rows > 8 && !exact_grid)) return false;
    }
    // The narrow logits buffer holds eight rows. Only change proposal
    // grouping when the wider verifier already requires exact projections.
    if (proposals && (rows == 8 || std::strcmp(proposals, "8"))) return false;
    proposal_capacity = proposals ? 8 : 4;
    verify_rows = rows;
    // Only the final state of each chain goes into the live slot.
    prefix_capacity = std::max(6, 3 * std::min(capacity, chain_streams(4)));
    prefix_capacity = std::max(prefix_capacity, std::min(capacity, chain_streams(2)));
    return true;
}
