// Times AC-SpGEMM (third_party/acspgemm) on inputs written by
// benchmarks/spgemm.py, see ../spgemm.h.
//
//   acspgemm_spgemm <dir> [--precision f32|f64]
//
// AC-SpGEMM computes in single or in double precision, f32 by default.
//
// C is an empty matrix in every timed call. AC-SpGEMM's own benchmarks pass
// the C of the previous iteration, whose buffers Multiply reuses when the
// sizes fit, and report the time of Multiply's own timer, which starts after
// the chunk buffer is allocated and stops before it is freed.
//
// Built with gcc, the ESC kernel of AC-SpGEMM sorts with 32-bit keys for
// every B, also for a B with 2^22 columns or more, for which its source
// means to sort with 64-bit keys: Multiply.cu shifts by a count of leading
// zeros that it takes of 64 bits instead of 32. C can be wrong for such a B,
// and the status is still 0.

#include <exception>

#include "../spgemm.h"
#include "CSR.h"
#include "Multiply.h"

template <typename Val>
static void to_device(const harness::CSR<Val>& A, dCSR<Val>& device) {
    CSR<Val> host;
    host.alloc(A.m, A.n, A.nnz);
    std::copy(A.pos.begin(), A.pos.end(), host.row_offsets.get());
    std::copy(A.crd.begin(), A.crd.end(), host.col_ids.get());
    std::copy(A.val.begin(), A.val.end(), host.data.get());
    convert(device, host);
}

// C = A B. Returns a status, 0 for success.
template <typename Val>
static int multiply(const dCSR<Val>& A, const dCSR<Val>& B, dCSR<Val>& C) {
    // The parameters of AC-SpGEMM's test/runall.sh and source/main.cpp:
    // Threads, BlocksPerMP, NNZPerThread, InputElementsPerThreads,
    // RetainElementsPerThreads, MaxChunksToMerge, MaxChunksGeneralizedMerge
    // and MergePathOptions
    GPUMatrixMatrixMultiplyTraits traits(256, 3, 2, 4, 4, 16, 512, 8);
    traits.preferLoadBalancing = true;
    // Without the times of the stages, which take the merge kernels off
    // their streams
    ExecutionStats stats;
    stats.measure_all = false;
    try {
        ACSpGEMM::Multiply<Val>(A, B, C, traits, stats, false);
    } catch (const std::exception& error) {
        fprintf(stderr, "AC-SpGEMM failed: %s\n", error.what());
        return 1;
    }
    return 0;
}

template <typename Val>
static void benchmark(const std::string& dir) {
    dCSR<Val> A, B;
    to_device(harness::read_csr<Val>(dir + "/A.bin"), A);
    to_device(harness::read_csr<Val>(dir + "/B.bin"), B);

    harness::benchmark_spgemm(
        dir,
        [&]() {
            dCSR<Val> C;
            return multiply(A, B, C);
        },
        [&]() {
            dCSR<Val> C;
            harness::CSRResult<Val> result;
            result.status = multiply(A, B, C);
            if (result.status != 0) {
                return result;
            }
            const auto pos = harness::to_host(C.row_offsets, C.rows + 1);
            const auto crd = harness::to_host(C.col_ids, C.nnz);
            result.pos.assign(pos.begin(), pos.end());
            result.crd.assign(crd.begin(), crd.end());
            result.val = harness::to_host(C.data, C.nnz);
            return result;
        });
}

int main(int argc, char** argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <dir> [--precision f32|f64]\n", argv[0]);
        return 1;
    }
    if (harness::wants_f64(argc - 2, argv + 2)) {
        benchmark<double>(argv[1]);
    } else {
        benchmark<float>(argv[1]);
    }
    return 0;
}
