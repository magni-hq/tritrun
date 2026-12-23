#pragma once

// Without drafts, both state pointers of a layer alias. Skipping commit()
// leaves the buffer index unchanged but step() overwrites the state itself.
// Keep the stock in-place kernels and graph pointers. Copy only mutable
// prefix state. KV writes at and after the replay position are overwritten.
struct ReplayState {
    struct Range { float* live; float* saved; size_t bytes; };
    Engine& engine;
    const int index;
    std::vector<Range> ranges;
    float* storage = nullptr;

    explicit ReplayState(Engine& e) : engine(e), index(e.cur) {
        const size_t conv = 3 * QKV, gdn = 48 * 128 * 128;
        size_t words = 0;
        for (auto& layer : e.L) if (layer.recr) words += conv + gdn;
        CK(cudaMalloc(&storage, words * sizeof(float)));
        float* dst = storage;
        for (auto& layer : e.L) if (layer.recr) {
            ranges.push_back({layer.conv[index], dst, conv * sizeof(float)});
            dst += conv;
            ranges.push_back({layer.gdn[index], dst, gdn * sizeof(float)});
            dst += gdn;
        }
        for (auto& r : ranges)
            CK(cudaMemcpyAsync(r.saved, r.live, r.bytes, cudaMemcpyDeviceToDevice, e.st));
        e.sync();
    }

    ReplayState(const ReplayState&) = delete;
    ReplayState& operator=(const ReplayState&) = delete;
    ~ReplayState() { CK(cudaFree(storage)); }

    void restore() const {
        if (engine.cur != index) std::abort();
        for (auto& r : ranges)
            CK(cudaMemcpyAsync(r.live, r.saved, r.bytes, cudaMemcpyDeviceToDevice, engine.st));
        engine.sync();
    }
};
