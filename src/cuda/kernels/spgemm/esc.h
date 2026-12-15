#pragma once

#include <cub/device/device_segmented_sort.cuh>
#include <utility>

#include "common.h"
#include "kernels/compress.h"

// The steps of ESC after the expansion. They work on n products in row order:
// the products of row i are [R[i], R[i + 1]), and R has m + 1 entries. Col is
// the type of the columns of the products, int32_t or a narrower unsigned
// integer that the columns fit in. Val is the type of the values, float or
// double.

namespace spgemm {

// C for an A B without products
template <typename Val>
CSRMatrixOut<Val> no_products(int32_t m) {
    Buffer<int32_t> C_pos(m + 1);
    CHECK_CUDA(cudaMemsetAsync(C_pos.ptr, 0, (m + 1) * sizeof(int32_t),
                               DEFAULT_STREAM));
    return {C_pos.release(), nullptr, nullptr, 0};
}

// Sorts the products of each row by column. cols and vals hold the sorted
// products afterwards.
template <typename Col, typename Val>
void sort_rows(Buffer<Col>& cols, Buffer<Val>& vals, int32_t n, int32_t m,
               const int32_t* R) {
    // The sort needs a second pair of buffers, and leaves the sorted
    // products in either pair
    Buffer<Col> cols_alt(n);
    Buffer<Val> vals_alt(n);
    cub::DoubleBuffer<Col> d_cols(cols.ptr, cols_alt.ptr);
    cub::DoubleBuffer<Val> d_vals(vals.ptr, vals_alt.ptr);
    run_cub([&](void* temp, size_t& bytes) {
        return cub::DeviceSegmentedSort::SortPairs(
            temp, bytes, d_cols, d_vals, n, m, R, R + 1, DEFAULT_STREAM);
    });
    if (d_cols.Current() != cols.ptr) {
        std::swap(cols.ptr, cols_alt.ptr);
    }
    if (d_vals.Current() != vals.ptr) {
        std::swap(vals.ptr, vals_alt.ptr);
    }
}

// Count, in rounds: see ROUNDS. The first product of each column of a row
// holds a nonzero, which is the sum of the products of that column. Each
// warp of products gets the mask and the count of its nonzeros.
template <typename Col>
__global__ void count_sorted_kernel(const int32_t* R, int32_t m,
                                    const Col* cols, int32_t n, uint32_t* masks,
                                    int32_t* counts) {
    const int32_t thread = blockIdx.x * blockDim.x + threadIdx.x;
    const int32_t lane = thread % warpSize;
    const int32_t warp_begin = (thread - lane) * ROUNDS;
    // The row of the product of the round before
    int32_t i = 0;
    for (int32_t round = 0; round < ROUNDS; round++) {
        const int32_t t = warp_begin + round * warpSize + lane;
        const int32_t last_i = __shfl_sync(0xffffffff, i, warpSize - 1);
        bool nonzero = false;
        if (t < n) {
            i = round == 0 ? find_offset(R, m, t)
                           : find_offset(R, m, last_i, t);
            // The first product of the row, or a new column
            nonzero = t == R[i] || cols[t] != cols[t - 1];
        }
        const uint32_t mask = __ballot_sync(0xffffffff, nonzero);
        if (lane == 0 && t < n) {
            masks[t / warpSize] = mask;
            counts[t / warpSize] = cuda::std::popcount(mask);
        }
    }
}

// Count and sum on the n sorted products. Fills masks and offsets
// (num_warps(n) + 1 entries each) for Ranks, and returns the number of
// nonzeros.
template <typename Col>
int32_t count_sorted(const int32_t* R, int32_t m, const Col* cols, int32_t n,
                     uint32_t* masks, int32_t* offsets) {
    // Count, into offsets
    count_sorted_kernel<Col>
        <<<num_round_blocks(n), BLOCK_SIZE, 0, DEFAULT_STREAM>>>(
            R, m, cols, n, masks, offsets);
    CHECK_CUDA(cudaGetLastError());
    sum_counts(masks, offsets, n);
    return read_scalar(offsets + num_warps(n));
}

// Emit, in rounds: see ROUNDS. Each warp sums its products of the same
// nonzero, and the last of them adds the sum to the nonzero, so a nonzero
// gets one add per warp that its products are in. ranks are of
// count_sorted. val must be zero.
//
// Place says where the nonzeros go. The nonzero of product t, which is the
// o-th nonzero, is written to entry place(i, o) of crd and val, where i is
// place.row(t), or place.row(from, t) for a `from` that is the row of an
// earlier product. Its column is place.col(cols[t]).
template <typename Col, typename Val, typename Place>
__global__ void emit_kernel(Ranks ranks, const Col* cols, const Val* vals,
                            int32_t n, Place place, int32_t* crd, Val* val) {
    const int32_t thread = blockIdx.x * blockDim.x + threadIdx.x;
    const int32_t lane = thread % warpSize;
    const int32_t warp_begin = (thread - lane) * ROUNDS;
    // The row of the product of the round before
    int32_t i = 0;
    for (int32_t round = 0; round < ROUNDS; round++) {
        const int32_t t = warp_begin + round * warpSize + lane;
        const int32_t warp = t / warpSize;
        const int32_t last_i = __shfl_sync(0xffffffff, i, warpSize - 1);
        // The whole warp is past the last product, in this round and in
        // the ones after
        if (warp * warpSize >= n) {
            break;
        }
        // Lanes of the first product of each nonzero
        const uint32_t heads = ranks.masks[warp];

        // Sum of the products of the same nonzero in the lanes up to this
        // one. After the step with distance d, sum covers the 2 d lanes up
        // to this one.
        Val sum = t < n ? vals[t] : 0;
        for (int32_t d = 1; d < warpSize; d *= 2) {
            const Val before = __shfl_up_sync(0xffffffff, sum, d);
            if (lane >= d) {
                // The product d lanes before is of the same nonzero if no
                // nonzero starts after it
                const uint32_t between = ((1u << d) - 1) << (lane - d + 1);
                if ((heads & between) == 0) {
                    sum += before;
                }
            }
        }

        // The last product of a nonzero in this warp has the sum
        const bool last_lane = lane == warpSize - 1;
        const bool last = t == n - 1 || last_lane || (heads >> (lane + 1) & 1);
        if (t >= n || !last) {
            continue;
        }
        // The last lane has such a product, so the round after has a row
        // to search from
        i = round == 0 ? place.row(t) : place.row(last_i, t);
        const int32_t o = place(i, ranks.before(t + 1) - 1);
        crd[o] = place.col(cols[t]);
        // Only a nonzero with products in other warps needs an atomic add
        const bool starts_here = (heads & ((2u << lane) - 1)) != 0;
        const bool ends_here =
            t == n - 1 || !last_lane || (ranks.masks[warp + 1] & 1);
        if (starts_here && ends_here) {
            val[o] = sum;
        } else {
            atomicAdd(&val[o], sum);
        }
    }
}

// The nonzeros of the products are the nonzeros of C, in order, so their
// rows are not needed
struct InOrder {
    __device__ int32_t row(int32_t t) const { return 0; }
    __device__ int32_t row(int32_t from, int32_t t) const { return 0; }
    __device__ int32_t operator()(int32_t i, int32_t o) const { return o; }
    template <typename Col>
    __device__ int32_t col(Col col) const {
        return col;
    }
};

// Thread i writes the number of nonzeros before the first product of row i
__global__ inline void row_offsets_kernel(const int32_t* R, Ranks ranks,
                                          int32_t m, int32_t* pos) {
    const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i <= m) {
        pos[i] = ranks.before(R[i]);
    }
}

// Compress: C from the n products, with the products of each row sorted by
// cols, by adding the products with the same row and column. place is
// InOrder, or as InOrder with another col.
template <typename Col, typename Val, typename Place>
CSRMatrixOut<Val> compress_sorted(const Col* cols, const Val* vals, int32_t n,
                                  int32_t m, const int32_t* R, Place place) {
    Buffer<uint32_t> masks(num_warps(n) + 1);
    Buffer<int32_t> offsets(num_warps(n) + 1);
    const Ranks ranks{masks.ptr, offsets.ptr};
    const int32_t nnz = count_sorted(R, m, cols, n, masks.ptr, offsets.ptr);
    Buffer<int32_t> C_crd(nnz);
    Buffer<Val> C_val(nnz);
    CHECK_CUDA(
        cudaMemsetAsync(C_val.ptr, 0, nnz * sizeof(Val), DEFAULT_STREAM));
    emit_kernel<Col, Val, Place>
        <<<num_round_blocks(n), BLOCK_SIZE, 0, DEFAULT_STREAM>>>(
            ranks, cols, vals, n, place, C_crd.ptr, C_val.ptr);
    CHECK_CUDA(cudaGetLastError());

    // The offset of a row is the number of nonzeros before its first product
    Buffer<int32_t> C_pos(m + 1);
    row_offsets_kernel<<<num_blocks(m + 1), BLOCK_SIZE, 0, DEFAULT_STREAM>>>(
        R, ranks, m, C_pos.ptr);
    CHECK_CUDA(cudaGetLastError());

    return {C_pos.release(), C_crd.release(), C_val.release(), nnz};
}

// Sort and compress: C from the n products. cols and vals hold the sorted
// products afterwards.
template <typename Col, typename Val>
CSRMatrixOut<Val> sort_compress(Buffer<Col>& cols, Buffer<Val>& vals,
                                int32_t n, int32_t m, const int32_t* R) {
    // Sort the columns of each row
    sort_rows(cols, vals, n, m, R);
    return compress_sorted(cols.ptr, vals.ptr, n, m, R, InOrder{});
}

}  // namespace spgemm
