// c++ -std=c++17 bench/test_replay_state.cpp -o /tmp/test_replay && /tmp/test_replay
#include <algorithm>
#include <cassert>
#include <cstdlib>
#include <cstring>
#include <vector>

constexpr int QKV = 10240;
struct Layer {
    bool recr = false;
    float* conv[2]{};
    float* gdn[2]{};
};

// Queue host copies to exercise the synchronization boundary as well as
// the byte counts, buffer direction and selection of recurrent layers.
struct Copy { float* dst; float* src; size_t bytes; };
struct Engine {
    std::vector<Layer> L;
    int cur;
    std::vector<Copy> st;
    void sync() {
        for (auto c : st) std::memcpy(c.dst, c.src, c.bytes);
        st.clear();
    }
};
#define CK(call) call
constexpr int cudaMemcpyDeviceToDevice = 0;
void cudaMalloc(float** p, size_t n) { *p = new float[n / sizeof(float)]; }
void cudaFree(float* p) { delete[] p; }
void cudaMemcpyAsync(float* dst, float* src, size_t n, int, std::vector<Copy>& st) {
    st.push_back({dst, src, n});
}
#include "replay_state.hpp"

int main() {
    for (int cur : {0, 1}) {
        Engine e{{Layer{}, Layer{}, Layer{}}, cur, {}};
        std::vector<float> conv(3 * QKV), state(48 * 128 * 128);
        std::vector<float> other(conv.size()), last(state.size());
        e.L[0] = {true, {conv.data(), conv.data()}, {state.data(), state.data()}};
        auto& y = e.L[2];
        y.recr = true;
        y.conv[cur] = other.data();
        y.gdn[cur] = last.data();
        std::vector<std::vector<float>*> buffers{&conv, &state, &other, &last};
        int tag = 1;
        for (auto p : buffers) std::fill(p->begin(), p->end(), tag++);
        ReplayState prefix(e);
        assert(e.st.empty());
        for (int replay = 0; replay < 3; ++replay) {
            for (auto p : buffers) std::fill(p->begin(), p->end(), -replay);
            prefix.restore();
            assert(e.st.empty());
            tag = 1;
            for (auto p : buffers) {
                for (float x : *p) assert(x == tag);
                ++tag;
            }
        }
    }
}
