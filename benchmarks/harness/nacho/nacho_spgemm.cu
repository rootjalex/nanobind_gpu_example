// Times the SpGEMM that the Nacho compiler generates, on inputs written by
// benchmarks/spgemm.py, see ../spgemm.h. The build runs the compiler of
// third_party/nacho, which writes spgemm_gpu.{h,cu}.
//
//   nacho_spgemm <dir> --blocks <number of thread blocks>
//
// The kernels run with that many blocks of THREADS threads. Nacho's own
// benchmarks use 256 blocks. The generated SpGEMM computes in single
// precision, f32.

#include <cstdlib>
#include <cstring>

#include "../spgemm.h"
#include "spgemm_gpu.h"

// Threads per block, as in Nacho's own benchmarks
const int THREADS = 256;

using Output = spgemm::Z_tensor_format<int32_t, float>;

static void free_matrix(const Output& C) {
    cudaFreeAsync(C.dim_k_offsets, nullptr);
    cudaFreeAsync(C.dim_k_indices, nullptr);
    cudaFreeAsync(C.values, nullptr);
}

int main(int argc, char** argv) {
    if (argc != 4 || strcmp(argv[2], "--blocks") != 0) {
        fprintf(stderr, "Usage: %s <dir> --blocks <count>\n", argv[0]);
        return 1;
    }
    const std::string dir = argv[1];
    const int blocks = atoi(argv[3]);

    // Nacho allocates from the default pool of the device. Keep its freed
    // buffers, as the pools of the other systems do.
    int device;
    cudaGetDevice(&device);
    cudaMemPool_t pool;
    cudaDeviceGetDefaultMemPool(&pool, device);
    uint64_t threshold = UINT64_MAX;
    cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &threshold);

    const auto host_A = harness::read_csr<float>(dir + "/A.bin");
    const auto host_B = harness::read_csr<float>(dir + "/B.bin");
    const spgemm::a_tensor_format<int32_t, float> A{
        host_A.m,
        host_A.n,
        harness::to_device(host_A.pos, host_A.m + 1),
        host_A.nnz,
        harness::to_device(host_A.crd, host_A.nnz),
        harness::to_device(host_A.val, host_A.nnz),
        host_A.nnz};
    const spgemm::b_tensor_format<int32_t, float> B{
        host_B.m,
        host_B.n,
        harness::to_device(host_B.pos, host_B.m + 1),
        host_B.nnz,
        harness::to_device(host_B.crd, host_B.nnz),
        harness::to_device(host_B.val, host_B.nnz),
        host_B.nnz};

    harness::benchmark_spgemm(
        dir,
        [&]() {
            free_matrix(spgemm::spgemm_gpu_i32_f32(A, B, blocks, THREADS));
            return 0;
        },
        [&]() {
            const Output C = spgemm::spgemm_gpu_i32_f32(A, B, blocks, THREADS);
            harness::CSRResult<float> result;
            result.pos = harness::to_host(C.dim_k_offsets, host_A.m + 1);
            result.crd = harness::to_host(C.dim_k_indices, C.dim_k_length);
            result.val = harness::to_host(C.values, C.dim_k_length);
            free_matrix(C);
            return result;
        });
    return 0;
}
