#include <algorithm>
#include <cuda/functional>
#include <utility>

#include "common.h"
#include "kernels/compress.h"

namespace {

// One slot of a hash table. key is the row + 1, so zeroed memory is an
// empty table.
struct Slot {
    int32_t key;
    float val;
};

// Threads of a thread block of hash_kernel. Each has ROUNDS products.
const int32_t HASH_THREADS = 64;
const int32_t BLOCK_PRODUCTS = HASH_THREADS * ROUNDS;
// Slots of each table in shared memory, so that it is at most half full
const int32_t SMEM_SLOTS = 2 * BLOCK_PRODUCTS;

using Hash = cuda::hash<int32_t, cuda::hash_algorithm::xxhash_32>;

// Adds v to the value of row i
__device__ void table_add(Slot* table, uint32_t n_slots, int32_t i, float v) {
    uint32_t slot = Hash{}(i) % n_slots;
    while (true) {
        int32_t key = table[slot].key;
        if (key == 0) {
            key = atomicCAS(&table[slot].key, 0, i + 1);
        }
        if (key == 0 || key == i + 1) {
            atomicAdd(&table[slot].val, v);
            return;
        }
        slot = slot + 1 == n_slots ? 0 : slot + 1;
    }
}

// Flushes a row of a table in shared memory to the global table
struct TableFlush {
    Slot* table;
    uint32_t n_slots;

    __device__ void operator()(int32_t i, float v) const {
        table_add(table, n_slots, i, v);
    }
};

// Flushes a row of a table in shared memory to a dense vector
struct DenseFlush {
    float* w;

    __device__ void operator()(int32_t i, float v) const {
        atomicAdd(&w[i], v);
    }
};

// Each block adds BLOCK_PRODUCTS consecutive products to a table in shared
// memory, in rounds: see ROUNDS. It then flushes the table.
template <typename Flush>
__global__ void hash_kernel(CSCMatrix A, SparseVector x, const int32_t* T,
                            int32_t n, Flush flush) {
    __shared__ Slot smem[SMEM_SLOTS];

    for (int32_t slot = threadIdx.x; slot < SMEM_SLOTS; slot += blockDim.x) {
        smem[slot] = {0, 0};
    }
    __syncthreads();

    const int32_t lane = threadIdx.x % warpSize;
    const int32_t warp_begin =
        blockIdx.x * BLOCK_PRODUCTS + (threadIdx.x - lane) * ROUNDS;
    // The nonzero of x of the product of the round before
    int32_t q = 0;
    for (int32_t round = 0; round < ROUNDS; round++) {
        const int32_t t = warp_begin + round * warpSize + lane;
        const int32_t last_q = __shfl_sync(0xffffffff, q, warpSize - 1);
        if (t >= n) {
            continue;
        }
        q = round == 0 ? find_offset(T, x.nnz, t)
                       : find_offset(T, x.nnz, last_q, t);
        const Product product = get_product(A, x, T, q, t);
        table_add(smem, SMEM_SLOTS, product.i, product.v);
    }
    __syncthreads();

    for (int32_t slot = threadIdx.x; slot < SMEM_SLOTS; slot += blockDim.x) {
        if (smem[slot].key != 0) {
            flush(smem[slot].key - 1, smem[slot].val);
        }
    }
}

// Every used slot of the global table holds one row
struct TableSlots {
    const Slot* table;

    __device__ bool nonzero(int32_t slot) const { return table[slot].key != 0; }
    __device__ int32_t crd(int32_t slot) const { return table[slot].key - 1; }
    __device__ float val(int32_t slot) const { return table[slot].val; }
};

}  // namespace

SparseVectorOut spmspv_hash(const CSCMatrix& A, const SparseVector& x) {
    Buffer<int32_t> T(x.nnz + 1);
    const int32_t n = partition(A, x, T.ptr);
    if (n == 0) {
        return {};
    }
    // Block and slot indices are int32_t
    if (n > INT32_MAX - BLOCK_PRODUCTS || std::min(n, A.m) > INT32_MAX / 2) {
        throw std::length_error("Failed to launch kernel, too many products");
    }

    // z has at most min(n, m) nonzeros, so the table is at most 2/3 full
    const uint32_t max_nnz = std::min(n, A.m);
    const uint32_t n_slots = max_nnz + (max_nnz + 1) / 2;
    Buffer<Slot> table(n_slots);
    CHECK_CUDA(
        cudaMemsetAsync(table.ptr, 0, n_slots * sizeof(Slot), DEFAULT_STREAM));

    const uint32_t n_blocks = (n + BLOCK_PRODUCTS - 1) / BLOCK_PRODUCTS;
    hash_kernel<TableFlush><<<n_blocks, HASH_THREADS, 0, DEFAULT_STREAM>>>(
        A, x, T.ptr, n, TableFlush{table.ptr, n_slots});
    CHECK_CUDA(cudaGetLastError());

    // Compress
    const Compressed z = compress(TableSlots{table.ptr}, n_slots);
    Buffer<int32_t> z_crd(z.crd);
    Buffer<float> z_val(z.val);

    // Sort
    Buffer<int32_t> crd_alt(z.nnz);
    Buffer<float> val_alt(z.nnz);
    const bool in_alt =
        sort_pairs(reinterpret_cast<uint32_t*>(z_crd.ptr),
                   reinterpret_cast<uint32_t*>(crd_alt.ptr), z_val.ptr,
                   val_alt.ptr, z.nnz, index_bits(A.m));
    if (in_alt) {
        std::swap(z_crd.ptr, crd_alt.ptr);
        std::swap(z_val.ptr, val_alt.ptr);
    }

    return {z_crd.release(), z_val.release(), z.nnz};
}

SparseVectorOut spmspv_hash_dense(const CSCMatrix& A, const SparseVector& x) {
    Buffer<int32_t> T(x.nnz + 1);
    const int32_t n = partition(A, x, T.ptr);
    if (n == 0) {
        return {};
    }
    // Block indices are int32_t
    if (n > INT32_MAX - BLOCK_PRODUCTS) {
        throw std::length_error("Failed to launch kernel, too many products");
    }

    Buffer<float> w(A.m);
    CHECK_CUDA(cudaMemsetAsync(w.ptr, 0, A.m * sizeof(float), DEFAULT_STREAM));

    const uint32_t n_blocks = (n + BLOCK_PRODUCTS - 1) / BLOCK_PRODUCTS;
    hash_kernel<DenseFlush><<<n_blocks, HASH_THREADS, 0, DEFAULT_STREAM>>>(
        A, x, T.ptr, n, DenseFlush{w.ptr});
    CHECK_CUDA(cudaGetLastError());

    const Compressed z = compress(DenseSlots{w.ptr}, A.m);
    return {z.crd, z.val, z.nnz};
}
