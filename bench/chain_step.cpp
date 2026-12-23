// Exercise production tile construction and rollback with distinct state,
// hidden and proposal values. The target intentionally rejects at every depth.
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <vector>
struct Engine {
    static constexpr int KMAX=128, D_MODEL=1, pair_width=4, prefix_capacity=6;
    static constexpr int conv_words=1, state_words=1, ctx=400, n_vocab=10000;
    int verify_width=0, calls=0, forwards=0;
    bool verifying_pairs=false;
    float hidden[128], *pair_hidden=hidden, hlast[8], saved[12];
    struct Layer { float conv[1][128], gdn[1][128]; };
    std::vector<Layer> batch_layers{Layer{}};
    std::vector<float*> pair_backup{saved};
    std::vector<int> lengths, pair_lengths;
    int match[128], filled[128];
    void sync() {}
    void pair_copy(float* dst,const float* src,size_t n=1) { std::copy_n(src,n,dst); }
    void pair_propose(int n,const int* ids,const int* slots,const int* pos,int* out,bool again) {
        ++calls;
        for(int i=0;i<n;++i) {
            int s=slots[i], d=pos[i]-lengths[s];
            assert(ids[i]==100+s+d);
            assert(hidden[s]==s+10*d);
            out[i]=ids[i]+1;
            if(again) hidden[s]+=10;
        }
    }
    void batch_forward(int k,const int* ids,const int* slots,const int* pos,int* out,
                       float*,int end,bool,bool) {
        ++forwards;
        assert(verifying_pairs && k<=8 && k%verify_width==0);
        assert(end==1+*std::max_element(pos,pos+k));
        int prefix=0;
        for(int i=0;i<k;++i) {
            int s=slots[i], d=i%verify_width;
            assert(pos[i]==lengths[s]+d && ids[i]==100+s+d);
            hlast[i]=pos[i]+1000;
            out[i]=ids[i]+1+(d==match[s]?500:0);
            if(d+1==verify_width) {
                batch_layers[0].conv[0][s]=pos[i];
                batch_layers[0].gdn[0][s]=-pos[i];
            } else {
                assert(prefix<6);
                saved[prefix]=pos[i];
                saved[6+prefix++]=-pos[i];
            }
        }
    }
    void pair_fill(int s,const float* h,const int* ids,int n,int pos) {
        assert(n==match[s] && pos==lengths[s]+1);
        for(int i=0;i<n;++i) assert(h[i]==pos+999+i && ids[i]==101+s+i);
        filled[s]+=n;
    }
#include "../src/chain_step.hpp"
};

int main() {
    int tested=0;
    for(int depth=1;depth<=3;++depth)
    for(int n=1;n<=128;++n)
    for(int mask=0;mask<16;++mask) {
        Engine e;
        int slots[128],ids[128],p[128],rows[512],counts[128];
        for(int i=0;i<n;++i) {
            int s=slots[i]=(i*53)%128;
            ids[i]=100+s;
            p[i]=50+s;
            e.hidden[s]=s;
            e.filled[s]=0;
            e.match[s]=(mask >> ((i%(8/(depth+1)))*(depth==1?1:2)))%(depth+1);
        }
        e.lengths.resize(128);
        for(int i=0;i<n;++i) e.lengths[slots[i]]=p[i];
        e.pair_lengths=e.lengths;
        ++p[n-1];
        assert(e.pair_step(n,ids,slots,p,rows,counts,depth)==-1 && !e.calls);
        --p[n-1];
        assert(!e.pair_step(n,ids,slots,p,rows,counts,depth));
        const int per=8/(depth+1), tiles=(n+per-1)/per;
        assert(e.forwards==tiles && e.calls==depth*tiles);
        for(int i=0;i<n;++i) {
            int s=slots[i], a=e.match[s], last=p[i]+a;
            assert(counts[i]==a+1 && e.filled[s]==a);
            assert(e.lengths[s]==last+1 && e.pair_lengths[s]==last+1);
            assert(e.hidden[s]==last+1000);
            assert(e.batch_layers[0].conv[0][s]==last && e.batch_layers[0].gdn[0][s]==-last);
            for(int j=0;j<=depth;++j)
                assert(rows[i*(depth+1)+j]==(j>a?-1:ids[i]+j+1+(j==a?500:0)));
            ++tested;
        }
    }
    for(int depth=-1;depth<=5;++depth) {
        const int w=depth+1;
        for(int pos: {0,1,Engine::ctx-w,Engine::ctx-w+1})
        for(int dup=0;dup<2;++dup) {
            Engine e;
            int slots[2]={3,dup?3:4},ids[2]={103,dup?103:104},p[2]={pos,pos},rows[16],counts[2];
            e.lengths.assign(128,0);
            for(int s: {3,4}) { e.lengths[s]=pos; e.hidden[s]=s; e.filled[s]=0; e.match[s]=0; }
            e.pair_lengths=e.lengths;
            const bool ok=depth>=1 && depth<=3 && pos>=1 && pos<=Engine::ctx-w && !dup;
            assert(e.pair_step(2,ids,slots,p,rows,counts,depth)==(ok?0:-1));
            assert(ok || (!e.calls && !e.forwards && e.lengths[3]==pos));
        }
    }
    printf("%d verified slot transitions\n",tested);
}
