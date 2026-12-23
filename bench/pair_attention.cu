// nvcc -DTR_QUAD_PREFILL -O3 --use_fast_math -std=c++17 -arch=sm_90 bench/pair_attention.cu -o pair
// Columns: kv8, heads per block, prefix length, paired, microseconds.
// Each position is printed only after byte comparison against independent chunks. Pass 2 or 4 as the first argument.
#include "../src/engine.cu"
#include <random>

template<class T> T* buffer(size_t n) {
    T* p;
    CK((cudaMalloc)((void**)&p, n * sizeof(T)));
    CK(cudaMemset(p, 0, n * sizeof(T)));
    return p;
}
template<class T> T* upload(const std::vector<T>& v) {
    T* p = buffer<T>(v.size());
    CK(cudaMemcpy(p, v.data(), v.size()*sizeof(T), cudaMemcpyHostToDevice));
    return p;
}
template<class T> void equal_bytes(const char* name, T* x, T* y, size_t n) {
    const size_t chunk = 1 << 20;
    std::vector<unsigned char> a(chunk), b(chunk);
    for (size_t i = 0; i < n*sizeof(T); i += chunk) {
        size_t count = std::min(chunk, n*sizeof(T)-i);
        CK(cudaMemcpy(a.data(), (char*)x+i, count, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(b.data(), (char*)y+i, count, cudaMemcpyDeviceToHost));
        if (memcmp(a.data(), b.data(), count)) {
            size_t j = 0;
            while (a[j] == b[j]) ++j;
            fprintf(stderr, "%s mismatch at byte %zu (%u vs %u)\n", name, i+j, a[j], b[j]);
            exit(1);
        }
    }
}


int main(int argc, char** argv) {
    const int chunks = argc > 1 ? atoi(argv[1]) : 2;
    if ((chunks != 2 && chunks != 4) || chunks * 128 > KMAX) return 2;
    const int rows = chunks * 128;
    Engine e;
    e.pair_count = chunks;
    for (int i = 0; i < chunks; ++i) e.pair_slots[i] = chunks - i - (i >= chunks/2);
    cudaDeviceProp prop;
    CK(cudaGetDeviceProperties(&prop, 0));
    e.ctx = 8192; e.n_sm = prop.multiProcessorCount; e.cc_major = prop.major;
    e.attn_setup();
    if (e.aw2_ver != 2) return 3; // Never time the serial fallback against itself.
    e.aw2_smax = 8;
    Layer b{};
    b.A.cols = 128; b.A.yrows = 14336;
    b.qnorm = b.knorm = upload(std::vector<float>(256, 1));
    std::mt19937 rng(42);
    std::vector<float> input(rows*b.A.yrows);
    for (float& x : input) x = std::uniform_real_distribution<float>(-1,1)(rng);
    auto proj = upload(input);
    const int n = rows*D_INNER;
    e.ybuf = buffer<float>(rows*24*258*8);
    e.Q = buffer<float>(n); e.gate = buffer<float>(n);
    e.d_pos = buffer<int>(1);
    auto ref = buffer<float>(n), out = buffer<float>(n);
    const size_t stride = e.kv_bytes()/2, count = (chunks+1)*stride;
    half *k = buffer<half>(count), *v = buffer<half>(count);
    half *kr = buffer<half>(count), *vr = buffer<half>(count);
    for (int i = 0; i <= chunks; ++i) {
        CK(cudaMemset(k+i*stride, 32+i, stride*2));
        CK(cudaMemset(v+i*stride, 37+i, stride*2));
    }
    CK(cudaMemcpy(kr,k,count*2,cudaMemcpyDeviceToDevice));
    CK(cudaMemcpy(vr,v,count*2,cudaMemcpyDeviceToDevice));
    cudaEvent_t start, stop;
    CK(cudaEventCreate(&start)); CK(cudaEventCreate(&stop));
    for (int pos : {0,128,256,512,896,1920,8064}) {
        CK(cudaMemcpy(e.d_pos,&pos,4,cudaMemcpyHostToDevice));
        auto run = [&](bool pair) {
            b.kc = pair ? k : kr; b.vc = pair ? v : vr;
            e.attn_out = pair ? out : ref;
            CK(cudaMemcpyAsync(e.ybuf,proj,input.size()*4,cudaMemcpyDeviceToDevice,e.st));
            CK(cudaEventRecord(start,e.st));
            if (pair) e.pair_attention(b,pos);
            else e.serial_pair_attention(b,pos);
            CK(cudaEventRecord(stop,e.st)); CK(cudaEventSynchronize(stop));
            float ms; CK(cudaEventElapsedTime(&ms,start,stop));
            return ms*1000;
        };
        run(false); run(true);
        equal_bytes("K",k,kr,count); equal_bytes("V",v,vr,count); equal_bytes("output",out,ref,n);
        for (int i=0;i<35;++i) for (int j=0;j<2;++j) {
            bool pair = (i+j)%2;
            float us = run(pair);
            if (i>=5) printf("%d %d %d %d %.3f\n",e.kv8,e.aw2_hpb,pos,pair,us);
        }
        fflush(stdout);
    }
}
