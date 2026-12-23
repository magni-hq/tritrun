#pragma once

// Count every candidate submitted to the verifier, including sibling leaves.
// Credit only accepted tokens actually returned, including a terminating EOS.
struct DraftStats {
    static int bounded(int width, int remaining) {
        return remaining <= 1 ? 0 : (width < remaining ? width : remaining - 1);
    }
    double proposed = 0;
    double accepted = 0;

    template<class Stop>
    bool emit(int chain, int leaves, const int* tokens, int matches,
              int* output, int& size, int limit, Stop stop) {
        proposed += chain + leaves;
        for (int i = 0; i < matches && size < limit; ++i) {
            output[size++] = tokens[i];
            ++accepted;
            if (stop(tokens[i])) return true;
        }
        return false;
    }
};
