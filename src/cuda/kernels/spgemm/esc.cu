#include <cub/device/device_radix_sort.cuh>

#include "sort_reduce.h"

using namespace spgemm;

namespace {

// Thread t writes its product to slot t. The products of a row of C are
// consecutive slots.
template <typename Col, typename Val>
struct EscScatter {
    Col* cols;
    Val* vals;

    __device__ void operator()(int32_t t, int32_t k, Val v) const {
        cols[t] = k;
        vals[t] = v;
    }
};

// ESC on n products, with the columns of the products as Col. With
// SortReduce, the sort and the compression are one step, see sort_reduce.h.
template <typename Col, bool SortReduce, typename Val>
CSRMatrixOut<Val> esc(const CSRMatrix<Val>& A, const CSRMatrix<Val>& B,
                      const int32_t* T, int32_t n) {
    Buffer<int32_t> R(A.m + 1);
    row_products(A, T, R.ptr);

    // Expand
    Buffer<Col> cols(n);
    Buffer<Val> vals(n);
    execute(A, B, T, n, EscScatter<Col, Val>{cols.ptr, vals.ptr});

    if constexpr (SortReduce) {
        return sort_reduce_compress(cols, vals, n, A.m, R.ptr,
                                    index_bits(B.n));
    } else {
        return sort_compress(cols, vals, n, A.m, R.ptr);
    }
}

// Computes the n products with the row in the key, in rounds: see ROUNDS.
// The key of a product is its row, then its column in the low col_bits
// bits.
template <typename Key, typename Val>
__global__ void keyed_execute_kernel(CSRMatrix<Val> A, CSRMatrix<Val> B,
                                     const int32_t* T, const int32_t* R,
                                     int32_t n, int col_bits, Key* keys,
                                     Val* vals) {
    const int32_t thread = blockIdx.x * blockDim.x + threadIdx.x;
    const int32_t lane = thread % warpSize;
    const int32_t warp_begin = (thread - lane) * ROUNDS;
    // The nonzero of A and the row of the product of the round before
    int32_t jp = 0;
    int32_t i = 0;
    for (int32_t round = 0; round < ROUNDS; round++) {
        const int32_t t = warp_begin + round * warpSize + lane;
        const int32_t last_jp = __shfl_sync(0xffffffff, jp, warpSize - 1);
        const int32_t last_i = __shfl_sync(0xffffffff, i, warpSize - 1);
        if (t >= n) {
            continue;
        }
        if (round == 0) {
            jp = find_offset(T, A.nnz, t);
            i = find_offset(R, A.m, t);
        } else {
            jp = find_offset(T, A.nnz, last_jp, t);
            i = find_offset(R, A.m, last_i, t);
        }
        const Product<Val> product = get_product(A, B, T, jp, t);
        keys[t] = static_cast<Key>(i) << col_bits | product.k;
        vals[t] = product.v;
    }
}

// The nonzeros of the products are the nonzeros of C, in order, and the
// column of a nonzero is the low bits of its key
template <typename Key>
struct KeyInOrder {
    Key col_mask;

    __device__ int32_t row(int32_t t) const { return 0; }
    __device__ int32_t row(int32_t from, int32_t t) const { return 0; }
    __device__ int32_t operator()(int32_t i, int32_t o) const { return o; }
    __device__ int32_t col(Key key) const { return key & col_mask; }
};

// ESC on n products with one sort of all products by row and column. A key
// has key_bits bits, of which the low col_bits are the column.
template <typename Key, typename Val>
CSRMatrixOut<Val> esc_one_sort(const CSRMatrix<Val>& A,
                               const CSRMatrix<Val>& B, const int32_t* T,
                               int32_t n, int col_bits, int key_bits) {
    Buffer<int32_t> R(A.m + 1);
    row_products(A, T, R.ptr);

    // Expand
    Buffer<Key> keys(n);
    Buffer<Val> vals(n);
    keyed_execute_kernel<Key, Val>
        <<<num_round_blocks(n), BLOCK_SIZE, 0, DEFAULT_STREAM>>>(
            A, B, T, R.ptr, n, col_bits, keys.ptr, vals.ptr);
    CHECK_CUDA(cudaGetLastError());

    // Sort. The sort needs a second pair of buffers, and leaves the sorted
    // products in either pair.
    Buffer<Key> keys_alt(n);
    Buffer<Val> vals_alt(n);
    cub::DoubleBuffer<Key> d_keys(keys.ptr, keys_alt.ptr);
    cub::DoubleBuffer<Val> d_vals(vals.ptr, vals_alt.ptr);
    run_cub([&](void* temp, size_t& bytes) {
        return cub::DeviceRadixSort::SortPairs(temp, bytes, d_keys, d_vals, n,
                                               0, key_bits, DEFAULT_STREAM);
    });

    // The products of a row are still the ones that R says, sorted by key
    const Key col_mask = (Key{1} << col_bits) - 1;
    return compress_sorted(d_keys.Current(), d_vals.Current(), n, A.m, R.ptr,
                           KeyInOrder<Key>{col_mask});
}

template <typename Val, bool NarrowKeys, bool SortReduce>
CSRMatrixOut<Val> esc_variant(const CSRMatrix<Val>& A,
                              const CSRMatrix<Val>& B) {
    Buffer<int32_t> T(A.nnz + 1);
    const int32_t n = partition(A, B, T.ptr);
    if (n == 0) {
        return no_products<Val>(A.m);
    }
    if (NarrowKeys && fits_uint16(B.n)) {
        return esc<uint16_t, SortReduce>(A, B, T.ptr, n);
    }
    return esc<int32_t, SortReduce>(A, B, T.ptr, n);
}

}  // namespace

template <typename Val, bool NarrowKeys>
CSRMatrixOut<Val> spgemm_esc(const CSRMatrix<Val>& A, const CSRMatrix<Val>& B) {
    return esc_variant<Val, NarrowKeys, false>(A, B);
}

template <typename Val>
CSRMatrixOut<Val> spgemm_esc_one_sort(const CSRMatrix<Val>& A,
                                      const CSRMatrix<Val>& B) {
    Buffer<int32_t> T(A.nnz + 1);
    const int32_t n = partition(A, B, T.ptr);
    if (n == 0) {
        return no_products<Val>(A.m);
    }
    // A key has the bits of a row of A and of a column of B
    const int col_bits = index_bits(B.n);
    const int key_bits = index_bits(A.m) + col_bits;
    if (key_bits <= 32) {
        return esc_one_sort<uint32_t>(A, B, T.ptr, n, col_bits, key_bits);
    }
    return esc_one_sort<unsigned long long>(A, B, T.ptr, n, col_bits,
                                            key_bits);
}

template <typename Val>
CSRMatrixOut<Val> spgemm_esc_sort_reduce(const CSRMatrix<Val>& A,
                                         const CSRMatrix<Val>& B) {
    return esc_variant<Val, true, true>(A, B);
}

// The variants for float and for double
template CSRMatrixOut<float> spgemm_esc<float, true>(
    const CSRMatrix<float>&, const CSRMatrix<float>&);
template CSRMatrixOut<float> spgemm_esc<float, false>(
    const CSRMatrix<float>&, const CSRMatrix<float>&);
template CSRMatrixOut<double> spgemm_esc<double, true>(
    const CSRMatrix<double>&, const CSRMatrix<double>&);
template CSRMatrixOut<double> spgemm_esc<double, false>(
    const CSRMatrix<double>&, const CSRMatrix<double>&);
template CSRMatrixOut<float> spgemm_esc_sort_reduce<float>(
    const CSRMatrix<float>&, const CSRMatrix<float>&);
template CSRMatrixOut<double> spgemm_esc_sort_reduce<double>(
    const CSRMatrix<double>&, const CSRMatrix<double>&);
template CSRMatrixOut<float> spgemm_esc_one_sort<float>(
    const CSRMatrix<float>&, const CSRMatrix<float>&);
template CSRMatrixOut<double> spgemm_esc_one_sort<double>(
    const CSRMatrix<double>&, const CSRMatrix<double>&);
