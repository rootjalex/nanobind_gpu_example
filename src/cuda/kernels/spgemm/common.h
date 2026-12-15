#pragma once

#include "kernels/launch.h"
#include "kernels/partition.h"
#include "spgemm.h"

namespace spgemm {

// Every nonzero A(i, j) has one product per nonzero of row j of B.
// Fills T (nnz(A) + 1 entries) with the offset of the products of each
// nonzero of A. Returns the total number of products n, which is also
// T[nnz(A)].
template <typename Val>
int32_t partition(const CSRMatrix<Val>& A, const CSRMatrix<Val>& B,
                  int32_t* T) {
    return ::partition(B.pos, A.crd, A.nnz, T);
}

// A(i, j) B(j, k), one term of C(i, k). The products are in the order of the
// nonzeros of A, so the products of a row are consecutive, and the row is not
// part of a product: row_products says where the products of each row are.
template <typename Val>
struct Product {
    int32_t k;
    Val v;
};

// The t-th product, which is of the nonzero jp of A
template <typename Val>
__device__ Product<Val> get_product(const CSRMatrix<Val>& A,
                                    const CSRMatrix<Val>& B, const int32_t* T,
                                    int32_t jp, int32_t t) {
    // The nonzero B(j, k) of the product
    const int32_t kp = B.pos[A.crd[jp]] + t - T[jp];
    return {B.crd[kp], A.val[jp] * B.val[kp]};
}

// The t-th product
template <typename Val>
__device__ Product<Val> get_product(const CSRMatrix<Val>& A,
                                    const CSRMatrix<Val>& B, const int32_t* T,
                                    int32_t t) {
    return get_product(A, B, T, find_offset(T, A.nnz, t), t);
}

// Thread i writes the offset of the products of row i
__global__ inline void row_products_kernel(const int32_t* A_pos, int32_t m,
                                           const int32_t* T, int32_t* R) {
    const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i <= m) {
        R[i] = T[A_pos[i]];
    }
}

// Fills R (m + 1 entries) with the offset of the products of each row of A:
// the products of row i are [R[i], R[i + 1])
template <typename Val>
void row_products(const CSRMatrix<Val>& A, const int32_t* T, int32_t* R) {
    row_products_kernel<<<num_blocks(A.m + 1), BLOCK_SIZE, 0, DEFAULT_STREAM>>>(
        A.pos, A.m, T, R);
    CHECK_CUDA(cudaGetLastError());
}

// Computes the n products and scatters them, in rounds: see ROUNDS
template <typename Val, typename Scatter>
__global__ void execute_kernel(CSRMatrix<Val> A, CSRMatrix<Val> B,
                               const int32_t* T, int32_t n, Scatter scatter) {
    const int32_t thread = blockIdx.x * blockDim.x + threadIdx.x;
    const int32_t lane = thread % warpSize;
    const int32_t warp_begin = (thread - lane) * ROUNDS;
    // The nonzero of A of the product of the round before
    int32_t jp = 0;
    for (int32_t round = 0; round < ROUNDS; round++) {
        const int32_t t = warp_begin + round * warpSize + lane;
        const int32_t last_jp = __shfl_sync(0xffffffff, jp, warpSize - 1);
        if (t >= n) {
            continue;
        }
        jp = round == 0 ? find_offset(T, A.nnz, t)
                        : find_offset(T, A.nnz, last_jp, t);
        const Product<Val> product = get_product(A, B, T, jp, t);
        scatter(t, product.k, product.v);
    }
}

template <typename Val, typename Scatter>
void execute(const CSRMatrix<Val>& A, const CSRMatrix<Val>& B, const int32_t* T,
             int32_t n, Scatter scatter) {
    if (n == 0) {
        return;
    }
    execute_kernel<Val, Scatter>
        <<<num_round_blocks(n), BLOCK_SIZE, 0, DEFAULT_STREAM>>>(A, B, T, n,
                                                                 scatter);
    CHECK_CUDA(cudaGetLastError());
}

}  // namespace spgemm
