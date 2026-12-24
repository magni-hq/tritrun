#pragma once

// End-of-generation tokens differ between vocabularies. Keep the choice on
// the slot, and gather in logit order (including repeated verification rows).
struct BatchEog {
    int count;
    int ids[8];

    bool set(const int* values, int n, int vocab) {
        if (n < 0 || n > 8 || n >= vocab || (n && !values)) return false;
        for (int i = 0; i < n; ++i) {
            if (values[i] < 0 || values[i] >= vocab) return false;
            for (int j = 0; j < i; ++j) if (values[i] == values[j]) return false;
        }
        count = n;
        for (int i = 0; i < n; ++i) ids[i] = values[i];
        return true;
    }

#ifdef __CUDACC__
    __host__ __device__
#endif
    bool excludes(int id) const {
        for (int i = 0; i < count; ++i) if (ids[i] == id) return true;
        return false;
    }
};

struct LogitMasks {
    BatchEog rows[KLOG];
};

inline LogitMasks gather_masks(const BatchEog* masks, const int* slots, int n) {
    LogitMasks tile = {};
    if (slots) for (int i = 0; i < n; ++i) tile.rows[i] = masks[slots[i]];
    return tile;
}
