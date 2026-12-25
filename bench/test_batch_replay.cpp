#include <initializer_list>
#include "../src/batch_replay.hpp"
#include <cassert>
int main() {
    BatchReplay r;
    for (int k : {8,32,64,128,8}) {
        for (int splits : {1,2,64}) {
            for (int cur : {0,1}) {
                assert(r.select(k,splits,cur,true)==BatchReplay::eager);
                assert(r.select(k,splits,cur,true)==BatchReplay::eager);
                assert(r.select(k,splits,cur,true)==BatchReplay::capture);
                assert(r.select(k,splits,cur,true)==BatchReplay::launch);
                assert(r.select(k,splits,cur,false)==BatchReplay::eager);
            }
        }
    }
    for (auto value : {"0","1","10","","true"}) {
        setenv("TR_BATCH_GRAPH",value,1);
        assert(BatchReplay::enabled() == (*value=='1' && !value[1]));
    }
}
