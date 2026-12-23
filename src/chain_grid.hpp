// Included inside Engine. Keep proposal tiles unchanged. Larger target
// tiles require the exact projection grid and more rollback storage.
int verify_rows = 8, prefix_capacity = 6;

int chain_streams(int width) const {
    return (verify_rows / 8) * (8 / width);
}

bool configure_chain_grid(const char* setting, int capacity) {
    int rows = 8;
    if (setting) {
        for (; rows <= KMAX; rows *= 2)
            if (!std::strcmp(setting, std::to_string(rows).c_str())) break;
        if (rows > KMAX || rows > kmax || (rows > 8 && !exact_grid)) return false;
    }
    verify_rows = rows;
    // Only the final state of each chain goes into the live slot.
    prefix_capacity = std::max(6, 3 * std::min(capacity, chain_streams(4)));
    prefix_capacity = std::max(prefix_capacity, std::min(capacity, chain_streams(2)));
    return true;
}
