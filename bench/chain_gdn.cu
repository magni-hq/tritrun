// nvcc -std=c++17 -O3 --use_fast_math -arch=sm_90 bench/chain_gdn.cu -o chain_gdn
// Synthetic recurrent layer only. Compare every state, prefix, and output bit.
#include "../src/engine.cu"
#include <random>

namespace {
template<class T> T* upload_vec(const std::vector<T>& v) {
    T* p;
    CK((cudaMalloc)((void**)&p, v.size()*sizeof(T)));
    CK(cudaMemcpy(p, v.data(), v.size()*sizeof(T), cudaMemcpyHostToDevice));
    return p;
}

constexpr size_t words = 48 * 128 * 128;
constexpr int slots = 8, repeats = 32;
template<int Width> void check_width(int n) {
    const int rows = n * Width;
    const size_t total = (slots+6)*words + 8*D_INNER;
    std::mt19937 rng(239 + rows);
    std::vector<float> data(8*(QKV + GATE96) + 96), init(total);
    for (auto& x : data) x = std::uniform_real_distribution<float>(-.1f, .1f)(rng);
    for (auto& x : init) x = std::uniform_real_distribution<float>(-.5f, .5f)(rng);
    std::vector<int> ids(rows), pos(rows);
    for (int i=0; i<rows; ++i) {
        ids[i] = (7+3*(i/Width))%slots;
        pos[i] = 8192 + 32*ids[i] + i%Width;
    }
    for (int h=0;h<48;++h) data[data.size()-48+h] = -.1f-.01f*h;
    auto q = upload_vec(data), gates = q+8*QKV, dt = gates+8*GATE96, a = dt+48;
    auto index = upload_vec(ids), positions = upload_vec(pos);
    auto seed = upload_vec(init), pool = upload_vec(init);
    auto prefix = pool+slots*words, out = prefix+6*words;
    auto launch = [&](bool carry) {
        if (carry) chain_gdn_kernel<Width><<<dim3(48,16,n),256>>>(q,gates,dt,a,pool,out,index,prefix);
        else batch_gdn_kernel<<<dim3(48,16,rows),256>>>(q,gates,dt,a,pool,out,rows,index,positions,prefix,Width);
    };
    std::vector<float> ref(total), got(total);
    auto reset = [&]{ CK(cudaMemcpyAsync(pool,seed,total*sizeof(float),cudaMemcpyDeviceToDevice)); };
    auto compare = [&]{
        CK(cudaMemcpy(got.data(),pool,total*sizeof(float),cudaMemcpyDeviceToHost));
        if (memcmp(ref.data(),got.data(),total*sizeof(float))) {
            for (size_t i=0;i<total;++i) if (memcmp(&ref[i],&got[i],sizeof(float))) {
                fprintf(stderr,"width %d chains %d mismatch at word %zu: %a %a\n",Width,n,i,ref[i],got[i]);
                abort();
            }
        }
    };
    launch(false);
    CK(cudaMemcpy(ref.data(),pool,total*sizeof(float),cudaMemcpyDeviceToHost));
    reset(); launch(true); compare();
    cudaEvent_t start, stop;
    CK(cudaEventCreate(&start)); CK(cudaEventCreate(&stop));
    for (int trial=0; trial<3; ++trial) {
        for (int arm=0; arm<4; ++arm) {
            bool carry = arm==1 || arm==2;
            reset();
            CK(cudaEventRecord(start));
            for (int j=0;j<repeats;++j) launch(carry);
            CK(cudaEventRecord(stop)); CK(cudaEventSynchronize(stop));
            float ms;
            CK(cudaEventElapsedTime(&ms,start,stop));
            if (arm==0) CK(cudaMemcpy(ref.data(),pool,total*sizeof(float),cudaMemcpyDeviceToHost));
            else compare();
            printf("{\"width\":%d,\"chains\":%d,\"trial\":%d,\"arm\":%d,\"us\":%.6f}\n",
                   Width,n,trial,arm,ms*1000/repeats);
        }
    }
    CK(cudaEventDestroy(start)); CK(cudaEventDestroy(stop));
    CK(cudaFree(pool)); CK(cudaFree(seed)); CK(cudaFree(index)); CK(cudaFree(positions)); CK(cudaFree(q));
}
}
int main() {
    for (int n=1;n<=4;++n) check_width<2>(n);
    for (int n=1;n<=2;++n) { check_width<3>(n); check_width<4>(n); }
}
