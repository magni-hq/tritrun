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
