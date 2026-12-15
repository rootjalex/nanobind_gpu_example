// Times spECK (third_party/speck) on inputs written by benchmarks/spgemm.py,
// see ../spgemm.h.
//
//   speck_spgemm <dir> [--precision f32|f64]
//
// spECK's library has the multiplication in single and in double precision.
// Its own executable only runs double precision.
//
// A timed call is one call of spECK's multiplication with an empty C, and
// the destruction of C. spECK's own executable passes the C of the previous
// iteration, and the multiplication keeps the arrays of a C that already has
// the right size, so its iterations after the first do not allocate C.

#include <exception>

#include "../spgemm.h"
#include "Multiply.h"

// Blocks per SM and threads per block, as in spECK's Executor.cpp
const int BLOCKS_PER_SM = 4;
const int THREADS = 1024;

template <typename Val>
static void to_speck(const harness::CSR<Val>& host, dCSR<Val>& A) {
    A.alloc(host.m, host.n, host.nnz);
    cudaMemcpy(A.row_offsets, host.pos.data(), (host.m + 1) * sizeof(int),
               cudaMemcpyHostToDevice);
    cudaMemcpy(A.col_ids, host.crd.data(), host.nnz * sizeof(int),
               cudaMemcpyHostToDevice);
    cudaMemcpy(A.data, host.val.data(), host.nnz * sizeof(Val),
               cudaMemcpyHostToDevice);
}

// C = A B, where C is empty. Returns a status, 0 for success.
template <typename Val>
static int multiply(const dCSR<Val>& A, const dCSR<Val>& B, dCSR<Val>& C,
                    spECK::spECKConfig& config) {
    // As in spECK's Executor.cpp with spECK's config.ini: spECK takes the
    // time of the call, and not the time of each stage
    Timings timings;
    timings.measureCompleteTime = true;
    try {
        spECK::MultiplyspECK<Val, BLOCKS_PER_SM, THREADS,
                             spECK_DYNAMIC_MEM_PER_BLOCK,
                             spECK_STATIC_MEM_PER_BLOCK>(A, B, C, config,
                                                         timings);
    } catch (const std::exception&) {
        // A CUDA error, which spECK has printed
        return 1;
    }
    // spECK prints its other errors and returns. C has no row offsets then.
    // It also has none when there are no products, in which case spECK
    // either leaves C as it was or gives it the shape of the result.
    const bool no_products =
        C.nnz == 0 && (A.nnz == 0 || B.nnz == 0 || C.rows == A.rows);
    return C.row_offsets || no_products ? 0 : 1;
}

template <typename Val>
static void benchmark(const std::string& dir) {
    const auto host_A = harness::read_csr<Val>(dir + "/A.bin");
    const auto host_B = harness::read_csr<Val>(dir + "/B.bin");
    dCSR<Val> A, B;
    to_speck(host_A, A);
    to_speck(host_B, B);

    // The streams and events of spECK, as in Executor.cpp
    spECK::spECKConfig config = spECK::spECKConfig::initialize(0);

    harness::benchmark_spgemm(
        dir,
        [&]() {
            dCSR<Val> C;
            return multiply(A, B, C, config);
        },
        [&]() {
            dCSR<Val> C;
            harness::CSRResult<Val> result;
            result.status = multiply(A, B, C, config);
            result.pos.assign(host_A.m + 1, 0);
            if (result.status == 0 && C.row_offsets) {
                // spECK's indices are unsigned
                result.pos = harness::to_host(
                    reinterpret_cast<const int*>(C.row_offsets), host_A.m + 1);
                result.crd = harness::to_host(
                    reinterpret_cast<const int*>(C.col_ids), C.nnz);
                result.val = harness::to_host(C.data, C.nnz);
            }
            return result;
        });
    config.cleanup();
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
