// Exercise production tile construction and rollback with distinct state,
// hidden and proposal values. The target intentionally rejects at every depth.
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <vector>
struct Engine {
    static constexpr int KMAX=128, D_MODEL=1, pair_width=4, prefix_capacity=6;
    static constexpr int conv_words=1, state_words=1, ctx=400, n_vocab=10000;
    int verify_width=0, calls=0, expected_depth=0;
    bool reject_only=false;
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
        assert(!reject_only && !verifying_pairs);
        ++calls;
        for(int i=0;i<n;++i) {
            int s=slots[i], d=pos[i]-lengths[s];
            assert(again == (d+1 < expected_depth));
            assert(ids[i]==100+s+d);
            assert(hidden[s]==s+10*d);
            out[i]=ids[i]+1;
            if(again) hidden[s]+=10;
        }
    }
    void batch_forward(int k,const int* ids,const int* slots,const int* pos,int* out,
                       float*,int end,bool,bool) {
        assert(verifying_pairs && k<=8 && k%verify_width==0);
        assert(end==1+*std::max_element(pos,pos+k));
        int prefix=0;
        for(int i=0;i<k;++i) {
            int s=slots[i], d=i%verify_width;
            assert(pos[i]==lengths[s]+d && ids[i]==100+s+d);
            hlast[i]=pos[i]+1000;
            out[i]=ids[i]+1+(d==match[s]?500:0);
            if(d+1==verify_width) {
                // A verifier must never extend a full match into the next stream.
                if(i+1<k && d==match[s]) out[i]=ids[i+1];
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

static void reject_invalid(int depth) {
    Engine e;
    int ids[]={100,101,102}, slots[]={0,1,2}, pos[]={20,21,22};
    int rows[12]={}, counts[3]={};
    e.lengths=e.pair_lengths={20,21,22};
    e.expected_depth=depth;
    e.reject_only=true;
    auto reject=[&](int& field, int value) {
        const int old=field;
        field=value;
        const auto before=e.lengths, draft=e.pair_lengths;
        assert(e.pair_step(3,ids,slots,pos,rows,counts,depth)==-1);
        assert(!e.calls && !e.verifying_pairs && e.lengths==before && e.pair_lengths==draft);
        assert(std::all_of(rows,rows+12,[](int x){return !x;}));
        assert(std::all_of(counts,counts+3,[](int x){return !x;}));
        field=old;
    };
    reject(depth,0);
    reject(depth,4);
    reject(slots[2],-1);
    reject(slots[2],3);
    reject(ids[2],-1);
    reject(ids[2],e.n_vocab);
    reject(e.lengths[2],21);
    reject(e.pair_lengths[2],21);
    // Isolate each guard by keeping both lengths consistent with the input.
    pos[2]=21; ids[2]=101;
    reject(slots[2],1);
    ids[2]=102;
    for(int p : {0, e.ctx-depth}) {
        e.lengths[2]=e.pair_lengths[2]=p;
        reject(pos[2],p);
    }
    e.lengths.resize(2);
    assert(e.pair_step(3,ids,slots,pos,rows,counts,depth)==-1 && !e.calls);
    assert(e.pair_step(0,ids,slots,pos,rows,counts,depth)==-1 && !e.calls);
}

int main() {
    for(int depth=1;depth<=3;++depth) reject_invalid(depth);
    int tested=0;
    for(int depth=1;depth<=3;++depth)
    for(int n=1;n<=128;++n)
    for(int mask=0;mask<16;++mask) {
        Engine e;
        e.expected_depth=depth;
        int slots[128],ids[128],p[128],rows[512],counts[128];
        for(int i=0;i<n;++i) {
            int s=slots[i]=(i*53)%128;
            ids[i]=100+s;
            p[i]=i==n-1 ? e.ctx-depth-1 : 50+s;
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
        assert(!e.verifying_pairs);
        for(int i=0;i<n;++i) {
            int s=slots[i], a=e.match[s], last=p[i]+a;
            assert(counts[i]==a+1 && e.filled[s]==a);
            assert(e.lengths[s]==last+1 && e.pair_lengths[s]==last+1);
            assert(e.hidden[s]==last+1000);
            assert(e.batch_layers[0].conv[0][s]==last && e.batch_layers[0].gdn[0][s]==-last);
            const int tile=8/(depth+1);
            for(int j=0;j<=depth;++j) {
                int expected=j>a ? -1 : ids[i]+j+1+(j==a?500:0);
                if(j==depth && j==a && i+1<n && (i+1)%tile) expected=ids[i+1];
                assert(rows[i*(depth+1)+j]==expected);
            }
            ++tested;
        }
    }
    printf("%d verified slot transitions\n",tested);
}
