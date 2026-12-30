// Included in Engine. Calibrate only in an isolated process, with no CUDA graph capture.
std::map<long long,int> wide_tiles;
template<class Launch>
void select_wide_tile(int tokens, int groups, int rows, int partitions, int fused,
                      bool rms, int original_nw, float* output, Launch launch) {
    const int original = 1280 + original_nw;
    const long long key = (((((long long) tokens * 1024 + groups)*1000000 + rows)*256 + partitions)*2 + !!fused)*2 + rms;
    const auto seen = wide_tiles.find(key);
    if (seen != wide_tiles.end()) { launch(seen->second); return; }
    char var[128];
    snprintf(var,sizeof var,"TR_TILE_%d_%d_%d_%d_%d_%d",tokens,groups,rows,partitions,fused,rms);
    auto allowed = [&](int code) {
        const int nw=code%10, tok=code/10;
        if ((nw!=2 && nw!=4 && nw!=8) || (tok!=32 && tok!=64 && tok!=128)) return false;
        const int halfrows = WIDE_ROWS(nw)/2;
        return !fused || (fused%halfrows==0 && (size_t)halfrows*tok*4<=wide_smem(tok,halfrows*2,cc_major));
    };
    if (!getenv("TR_CALIBRATE_TILES")) {
        const char* flag=getenv(var);
        int pick=flag?atoi(flag):original;
        if (!allowed(pick)) {fprintf(stderr,"bad tile %s\n",var);abort();}
        wide_tiles[key]=pick;
        launch(pick);
        return;
    }
    cudaStreamCaptureStatus capture;
    CK(cudaStreamIsCapturing(st,&capture));
    if (capture!=cudaStreamCaptureStatusNone) abort();
    const size_t bytes = (size_t)tokens*(fused?fused:rows*partitions)*sizeof(float);
    std::vector<unsigned char> reference(bytes), check(bytes);
    auto read = [&](int code, unsigned char* dest) {
        launch(code);
        CK(cudaMemcpyAsync(dest,output,bytes,cudaMemcpyDeviceToHost,st));
        CK(cudaStreamSynchronize(st));
    };
    read(original,reference.data());
    std::vector<int> valid;
    for(int c:{322,324,328,642,644,648,1282,1284,1288}) if(allowed(c)){
        CK(cudaMemsetAsync(output,0xff,bytes,st));
        read(c,check.data());
        if(reference!=check){fprintf(stderr,"DRIFT %s %d\n",var,c);abort();}
        valid.push_back(c);
    }
    cudaEvent_t a,b;
    CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    std::map<int,std::vector<float>> times;
    for(int block=0;block<7;block++){
        for(int c:valid){
            launch(c); CK(cudaEventRecord(a,st));
            for(int i=0;i<12;++i) launch(c);
            CK(cudaEventRecord(b,st)); CK(cudaEventSynchronize(b));
            float ms; CK(cudaEventElapsedTime(&ms,a,b));
            times[c].push_back(ms*1000/12);
        }
        std::rotate(valid.begin(),valid.begin()+1,valid.end());
    }
    CK(cudaEventDestroy(a)); CK(cudaEventDestroy(b));
    int best=original;
    for(auto& item:times){
        auto& x=item.second;
        std::sort(x.begin(),x.end());
        fprintf(stderr,"TIMING %s %d %.4f %.4f %.4f\n",var,item.first,x[1],x[3],x[5]);
    }
    for(int c:valid) if(times[c][3]<times[best][3])best=c;
    if(times[best][3]>.97*times[original][3])best=original;
    fprintf(stderr,"CHOICE %s %d %d\n",var,original,best);
    wide_tiles[key]=best;
    launch(best);
}
