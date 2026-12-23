#pragma once

// Count every candidate submitted to the verifier, including sibling leaves.
// Credit only accepted tokens actually returned, including a terminating EOS.
struct DraftStats {
    template<class LogitRows>
    static int bounded(int width, int remaining, LogitRows logit_rows) {
        if (remaining <= 1) return 0;
        if (width >= remaining) width = remaining - 1;
        // A shorter step can fall below the MMA threshold and lose logit rows.
        while (width > 0 && logit_rows(1 + width) != 1 + width) --width;
        return width;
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
