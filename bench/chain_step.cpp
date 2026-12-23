// Exercise production tile construction and rollback with distinct state,
// hidden and proposal values. The target intentionally rejects at every depth.
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <vector>
#include <cstring>
#include <string>
struct Engine {
    static constexpr int KMAX=128, D_MODEL=1, KLOG=8, kmax=KMAX;
    bool exact_grid=true;
    int targets=0;
#include "../src/chain_grid.hpp"
    static constexpr int conv_words=1, state_words=1, ctx=400, n_vocab=10000;
    int verify_width=0, calls=0;
    bool verifying_pairs=false;
    float hidden[128], *pair_hidden=hidden, hlast[KMAX], saved[192];
    struct Layer { float conv[1][128], gdn[1][128]; };
    std::vector<Layer> batch_layers{Layer{}};
    std::vector<float*> pair_backup{saved};
    std::vector<int> lengths, pair_lengths;
    int match[128], filled[128];
    void sync() {}
    void pair_copy(float* dst,const float* src,size_t n=1) { std::copy_n(src,n,dst); }
    void pair_propose(int n,const int* ids,const int* slots,const int* pos,int* out,bool again) {
        assert(n<=proposal_capacity);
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
        ++targets;
        assert(verifying_pairs && k<=verify_rows && k%verify_width==0);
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
                assert(prefix<prefix_capacity);
                saved[prefix]=pos[i];
                saved[prefix_capacity+prefix++]=-pos[i];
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

// Low-VRAM engines lower kmax below KMAX. A verifier tile must fit it.
struct LowVram {
    static constexpr int KMAX=128, KLOG=8;
    int kmax=32;
    bool exact_grid=true;
#include "../src/chain_grid.hpp"
};

int main() {
    Engine check;
    assert(check.configure_chain_grid(nullptr,128) && check.prefix_capacity==6);
    for(auto bad:{"","0","16x","-32","24","256"})
        assert(!check.configure_chain_grid(bad,128));
    for(auto bad:{"","0","4","08","8x","16"})
        assert(!check.configure_chain_grid("32",128,bad));
    assert(!check.configure_chain_grid("8",128,"8"));
    assert(check.configure_chain_grid("32",128,"8") && check.proposal_capacity==8);
    assert(check.configure_chain_grid("32",128) && check.proposal_capacity==4);
    check.exact_grid=false;
    assert(!check.configure_chain_grid("32",128,"8"));
    assert(!check.configure_chain_grid("16",128));
    check.exact_grid=true;
    LowVram low;
    assert(low.configure_chain_grid("32",128) && low.verify_rows==32);
    assert(!low.configure_chain_grid("64",128) && low.verify_rows==32);
    low.kmax=16;
    assert(!low.configure_chain_grid("32",128) && low.configure_chain_grid("16",128,"8"));
    int tested=0;
    for(int tile=8;tile<=128;tile*=2) {
        for(int capacity=1;capacity<=128;++capacity) {
            assert(check.configure_chain_grid(std::to_string(tile).c_str(),capacity));
            for(int w=2;w<=4;++w)
                assert((w-1)*std::min(capacity,check.chain_streams(w))<=check.prefix_capacity);
        }
        for(int wide=0;wide<=(tile>8);++wide)
        for(int depth=1;depth<=3;++depth)
        for(int n=1;n<=128;++n)
        for(int mask=0;mask<16;++mask) {
            Engine e;
            assert(e.configure_chain_grid(std::to_string(tile).c_str(),128,wide?"8":nullptr));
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
            const int group=8/(depth+1), streams=group*(tile/8);
            const int proposals=wide?std::min(8,streams):group;
            assert(e.calls==depth*((n+proposals-1)/proposals));
            assert(e.targets==(n+streams-1)/streams);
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
    }
    printf("%d verified slot transitions\n",tested);
}
