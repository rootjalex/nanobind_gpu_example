// Shared by the SpGEMM benchmark executable of every system.
//
//   <exe> <dir> [options]
//
// <dir>/A.bin, <dir>/B.bin: m, n, nnz, then the pos, crd and val arrays of
//                           the matrix in CSR
// <dir>/C.bin (written): status, nnz, then pos, crd and val of C = A B in CSR
// stdout: "RESULT <status> <median ms>"
//
// The time is the time of one call that allocates C, computes it, has nnz(C)
// on the host, and frees C again. It is the median of RUNS calls, after one
// warmup call, see harness.h.
#pragma once

#include "harness.h"

namespace harness {

// m x n matrix in CSR on the host
struct CSR {
    int m = 0, n = 0, nnz = 0;
    std::vector<int> pos, crd;
    std::vector<float> val;
};

inline CSR read_csr(const std::string& path) {
    FILE* file = fopen(path.c_str(), "rb");
    if (!file) {
        fprintf(stderr, "Failed to open %s\n", path.c_str());
        _exit(2);
    }
    const std::vector<int> shape = read_array<int>(file, 3);
    CSR A{shape[0], shape[1], shape[2]};
    A.pos = read_array<int>(file, A.m + 1);
    A.crd = read_array<int>(file, A.nnz);
    A.val = read_array<float>(file, A.nnz);
    fclose(file);
    return A;
}

// C on the host
struct CSRResult {
    int status = 0;
    std::vector<int> pos, crd;
    std::vector<float> val;
};

// Times a system on C = A B.
//
//   run()     The timed call. Returns a status, 0 for success.
//   result()  The same computation, returns C. Not timed.
template <typename Run, typename GetResult>
void benchmark_spgemm(const std::string& dir, Run run, GetResult result) {
    const auto timed = time_median(run);
    CSRResult C = result();
    C.status = std::max(C.status, timed.first);
    printf("RESULT %d %.6f\n", C.status, timed.second);
    fflush(stdout);

    FILE* file = fopen((dir + "/C.bin").c_str(), "wb");
    const int nnz = C.crd.size();
    fwrite(&C.status, sizeof(int), 1, file);
    fwrite(&nnz, sizeof(int), 1, file);
    fwrite(C.pos.data(), sizeof(int), C.pos.size(), file);
    fwrite(C.crd.data(), sizeof(int), nnz, file);
    fwrite(C.val.data(), sizeof(float), nnz, file);
    fclose(file);
}

}  // namespace harness
