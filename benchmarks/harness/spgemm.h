// Shared by the SpGEMM benchmark executable of every system.
//
//   <exe> <dir> [options]
//
// <dir>/A.bin, <dir>/B.bin: m, n, nnz, then the pos, crd and val arrays of
//                           the matrix in CSR, with values in single
//                           precision
// <dir>/C.bin (written): status, nnz, then pos, crd and val of C = A B in CSR
// stdout: "TIMED" after the timed calls, then "RESULT <status> <median ms>"
//
// A system computes in single or in double precision, f32 and f64. An
// executable that has both takes --precision f32 or --precision f64. In f64
// the values of A and B are the single precision values as doubles, and the
// values of C.bin are doubles.
//
// The time is the time of one call that allocates C, computes it, has nnz(C)
// on the host, and frees C again. It is the median of RUNS calls, after one
// warmup call, see harness.h. A system that times its own iterations says so
// at the top of its harness.
#pragma once

#include <cstring>

#include "harness.h"

namespace harness {

// Whether the options ask for double precision. Exits on an option that is
// not --precision f32 or --precision f64.
inline bool wants_f64(int n_options, char** options) {
    if (n_options == 0) {
        return false;
    }
    const bool f64 = n_options == 2 && strcmp(options[1], "f64") == 0;
    const bool f32 = n_options == 2 && strcmp(options[1], "f32") == 0;
    if (strcmp(options[0], "--precision") != 0 || !(f32 || f64)) {
        fprintf(stderr, "Expected --precision f32 or --precision f64\n");
        _exit(1);
    }
    return f64;
}

// m x n matrix in CSR on the host
template <typename Val>
struct CSR {
    int m = 0, n = 0, nnz = 0;
    std::vector<int> pos, crd;
    std::vector<Val> val;
};

template <typename Val>
CSR<Val> read_csr(const std::string& path) {
    FILE* file = fopen(path.c_str(), "rb");
    if (!file) {
        fprintf(stderr, "Failed to open %s\n", path.c_str());
        _exit(2);
    }
    const std::vector<int> shape = read_array<int>(file, 3);
    CSR<Val> A{shape[0], shape[1], shape[2]};
    A.pos = read_array<int>(file, A.m + 1);
    A.crd = read_array<int>(file, A.nnz);
    const std::vector<float> val = read_array<float>(file, A.nnz);
    A.val.assign(val.begin(), val.end());
    fclose(file);
    return A;
}

// C on the host
template <typename Val>
struct CSRResult {
    int status = 0;
    std::vector<int> pos, crd;
    std::vector<Val> val;
};

// Tells the benchmark that the timed calls are over. The time limit of a
// system ends here, so the copy of C to the host is not in it.
inline void timed() {
    printf("TIMED\n");
    fflush(stdout);
}

// Prints the status and the time of a system, and writes its C
template <typename Val>
void write_result(const std::string& dir, const CSRResult<Val>& C, double ms) {
    printf("RESULT %d %.6f\n", C.status, ms);
    fflush(stdout);

    FILE* file = fopen((dir + "/C.bin").c_str(), "wb");
    const int nnz = C.crd.size();
    fwrite(&C.status, sizeof(int), 1, file);
    fwrite(&nnz, sizeof(int), 1, file);
    fwrite(C.pos.data(), sizeof(int), C.pos.size(), file);
    fwrite(C.crd.data(), sizeof(int), nnz, file);
    fwrite(C.val.data(), sizeof(Val), nnz, file);
    fclose(file);
}

// Times a system on C = A B.
//
//   run()     The timed call. Returns a status, 0 for success.
//   result()  The same computation, returns C as a CSRResult. Not timed.
template <typename Run, typename GetResult>
void benchmark_spgemm(const std::string& dir, Run run, GetResult result) {
    const auto median = time_median(run);
    timed();
    auto C = result();
    C.status = std::max(C.status, median.first);
    write_result(dir, C, median.second);
}

}  // namespace harness
