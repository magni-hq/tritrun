// Check real layer strides and both allocation boundaries without a GPU.
#include <cassert>
#include <cstddef>
#include <cstdio>
#include <vector>
struct Storage {
    static constexpr size_t conv_words=3*10240, state_words=48*128*128;
    static constexpr size_t state=conv_words+state_words;
    static constexpr int cudaSuccess=0;
    std::vector<float*> pair_backup;
    size_t dev_bytes=0;
    float* extra=nullptr;
    int cudaMalloc(float** p,size_t bytes) {
        assert(!extra && bytes==313786368);
        *p=extra=new float[bytes/sizeof(float)];
        return 0;
    }
    void cudaGetLastError() {}
#include "../src/chain_storage.hpp"
};
int main() {
    Storage s;
    constexpr size_t state=Storage::state;
    auto first=new float[48*4*state];
    for(int i=0;i<48;i++){
        s.pair_backup.push_back(first+i*4*state);
        if(i%3==2) s.pair_backup.push_back(nullptr);
    }
    assert(!s.reserve_prefixes(128,1) && !s.reserve_prefixes(128,2));
    assert(!s.reserve_prefixes(1,3) && !s.extra);
    assert(!s.reserve_prefixes(2,3) && s.dev_bytes==313786368);
    assert(!s.reserve_prefixes(128,3) && !s.reserve_prefixes(128,1));
    int count=0;
    for(int j=0;j<64;++j) {
        auto p=s.pair_backup[j];
        if(j%4==3) { assert(!p); continue; }
        assert(p==(count<32 ? first+6*state*count : s.extra+6*state*(count-32)));
        p[0]=p[6*state-1]=float(count++);
    }
    assert(count==48 && s.prefix_capacity==6);
    delete[] first;
    delete[] s.extra;
    puts("48 layers: 32 reused, 16 added, 313786368 bytes deferred");
}
