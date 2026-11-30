#pragma once

#include <cuda/std/algorithm>

#include "kernels/launch.h"
#include "kernels/partition.h"
#include "spgemm.h"

namespace spgemm {

// Every nonzero A(i, j) has one product per nonzero of row j of B.
// Fills T (nnz(A) + 1 entries) with the offset of the products of each
// nonzero of A. Returns the total number of products n, which is also
// T[nnz(A)].
inline int32_t partition(const CSRMatrix& A, const CSRMatrix& B, int32_t* T) {
    return ::partition(B.pos, A.crd, A.nnz, T);
}

// A(i, j) B(j, k), one term of C(i, k). The products are in the order of the
// nonzeros of A, so the products of a row are consecutive, and the row is not
// part of a product: row_products says where the products of each row are.
struct Product {
    int32_t k;
    float v;
};

// The t-th product
__device__ inline Product get_product(const CSRMatrix& A, const CSRMatrix& B,
                                      const int32_t* T, int32_t t) {
    // The nonzero A(i, j) of the product
    const int32_t jp = cuda::std::upper_bound(T, T + A.nnz, t) - T - 1;
    // The nonzero B(j, k) of the product
    const int32_t kp = B.pos[A.crd[jp]] + t - T[jp];
    return {B.crd[kp], A.val[jp] * B.val[kp]};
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
inline void row_products(const CSRMatrix& A, const int32_t* T, int32_t* R) {
    row_products_kernel<<<num_blocks(A.m + 1), BLOCK_SIZE, 0, DEFAULT_STREAM>>>(
        A.pos, A.m, T, R);
    CHECK_CUDA(cudaGetLastError());
}

// First product of the row of product t
__device__ inline int32_t row_begin(const int32_t* R, int32_t m, int32_t t) {
    return *(cuda::std::upper_bound(R, R + m + 1, t) - 1);
}

// One past the last product of the row of product t
__device__ inline int32_t row_end(const int32_t* R, int32_t m, int32_t t) {
    return *cuda::std::upper_bound(R, R + m + 1, t);
}

// Thread t computes one product and scatters it
template <typename Scatter>
__global__ void execute_kernel(CSRMatrix A, CSRMatrix B, const int32_t* T,
                               int32_t n, Scatter scatter) {
    const int32_t t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n) {
        return;
    }
    const Product product = get_product(A, B, T, t);
    scatter(t, product.k, product.v);
}

template <typename Scatter>
void execute(const CSRMatrix& A, const CSRMatrix& B, const int32_t* T,
             int32_t n, Scatter scatter) {
    if (n == 0) {
        return;
    }
    execute_kernel<Scatter>
        <<<num_blocks(n), BLOCK_SIZE, 0, DEFAULT_STREAM>>>(A, B, T, n, scatter);
    CHECK_CUDA(cudaGetLastError());
}

}  // namespace spgemm
