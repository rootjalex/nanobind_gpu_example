#include <cub/device/device_scan.cuh>

#include "esc.h"
#include "kernels/block_reduce.h"

namespace {

// Expand and reduce: a thread block computes BLOCK_PRODUCTS consecutive
// products, sorts them by row on the bits [0, key_bits) of the rows, and
// sums each run of the same row. Run r of the block, in this order, is a
// reduced product. Its row and sum are written to slot r of the block in
// rows and vals, so the reduced products of a block are at the start of its
// slots. counts gets the number of reduced products of each thread block,
// and has a last entry for the end.
//
// A row can have products in every thread block, so a reduced product is
// not a nonzero of z yet. Row is an unsigned integer that the rows fit in.
template <typename Row>
__global__ void reduce_kernel(CSCMatrix A, SparseVector x, const int32_t* T,
                              int32_t n, int key_bits, Row* rows, float* vals,
                              int32_t* counts) {
    using Sort = RadixSort<Row, float>;
    using Discontinuity = cub::BlockDiscontinuity<Row, REDUCE_THREADS>;
    using Scan = cub::BlockScan<RunScan<float>, REDUCE_THREADS>;
    // The steps use the shared memory one after the other
    __shared__ union {
        typename Sort::TempStorage sort;
        typename Discontinuity::TempStorage discontinuity;
        typename Scan::TempStorage scan;
    } temp;
    // The reduced products, and how many there are
    __shared__ Row reduced_rows[BLOCK_PRODUCTS];
    __shared__ float reduced_vals[BLOCK_PRODUCTS];
    __shared__ int32_t reduced;

    const int32_t block_begin = blockIdx.x * BLOCK_PRODUCTS;

    // Expand, in ROUNDS rounds. A warp has consecutive products, and in
    // each round its threads take the next warpSize of them, one each.
    const int32_t lane = threadIdx.x % warpSize;
    const int32_t warp_begin = block_begin + (threadIdx.x - lane) * ROUNDS;
    Row keys[ROUNDS];
    float values[ROUNDS];
    // The nonzero of x of the product of the round before
    int32_t q = 0;
    for (int32_t round = 0; round < ROUNDS; round++) {
        const int32_t slot = warp_begin + round * warpSize + lane;
        // A slot past the last product gets the row of the last product
        // and a value of zero, which adds nothing to the sum of that row
        const int32_t t = cuda::std::min(slot, n - 1);
        // The products of this round come after the last product of the
        // round before, so their searches start where its search ended
        const int32_t last_q = __shfl_sync(0xffffffff, q, warpSize - 1);
        q = round == 0 ? find_offset(T, x.nnz, t)
                       : find_offset(T, x.nnz, last_q, t);
        const Product product = get_product(A, x, T, q, t);
        keys[round] = product.i;
        values[round] = slot < n ? product.v : 0;
    }

    // Sort. A thread then has ROUNDS consecutive products of the sorted
    // order.
    Sort::sort(temp.sort, keys, values, key_bits);
    __syncthreads();

    // Reduce: the last product of a run gets the sum of the run and the
    // number of runs up to it
    int32_t head[ROUNDS];
    int32_t tail[ROUNDS];
    Discontinuity(temp.discontinuity)
        .FlagHeadsAndTails(head, tail, keys, cuda::std::not_equal_to<>{});
    __syncthreads();
    RunScan<float> runs[ROUNDS];
    for (int32_t p = 0; p < ROUNDS; p++) {
        runs[p] = {head[p], values[p]};
    }
    Scan(temp.scan).InclusiveScan(runs, runs, AddRuns{});

    // Put the reduced products in shared memory, in order
    for (int32_t p = 0; p < ROUNDS; p++) {
        if (tail[p]) {
            reduced_rows[runs[p].count - 1] = keys[p];
            reduced_vals[runs[p].count - 1] = runs[p].sum;
        }
    }
    // The last product of the sorted order has the number of runs
    if (threadIdx.x == REDUCE_THREADS - 1) {
        reduced = runs[ROUNDS - 1].count;
    }
    __syncthreads();

    // Write the reduced products, in ROUNDS rounds. In each round the
    // threads of the block take consecutive ones.
    for (int32_t round = 0; round < ROUNDS; round++) {
        const int32_t r = round * REDUCE_THREADS + threadIdx.x;
        if (r < reduced) {
            rows[block_begin + r] = reduced_rows[r];
            vals[block_begin + r] = reduced_vals[r];
        }
    }
    if (threadIdx.x == 0) {
        counts[blockIdx.x] = reduced;
        // The entry for the end, after the last block, has no reduced
        // products
        if (blockIdx.x == gridDim.x - 1) {
            counts[gridDim.x] = 0;
        }
    }
}

// Copies the n_reduced reduced products from the slots of reduce_kernel, in
// the order of the thread blocks, in rounds: see ROUNDS. offsets has the
// number of reduced products before each of the n_blocks thread blocks.
template <typename Row>
__global__ void compact_kernel(const int32_t* offsets, int32_t n_blocks,
                               const Row* block_rows, const float* block_vals,
                               int32_t n_reduced, Row* rows, float* vals) {
    const int32_t thread = blockIdx.x * blockDim.x + threadIdx.x;
    const int32_t lane = thread % warpSize;
    const int32_t warp_begin = (thread - lane) * ROUNDS;
    // The thread block of the reduced product of the round before
    int32_t b = 0;
    for (int32_t round = 0; round < ROUNDS; round++) {
        const int32_t o = warp_begin + round * warpSize + lane;
        const int32_t last_b = __shfl_sync(0xffffffff, b, warpSize - 1);
        if (o >= n_reduced) {
            continue;
        }
        b = round == 0 ? find_offset(offsets, n_blocks, o)
                       : find_offset(offsets, n_blocks, last_b, o);
        const int32_t t = b * BLOCK_PRODUCTS + o - offsets[b];
        rows[o] = block_rows[t];
        vals[o] = block_vals[t];
    }
}

// Block-ESC on n products, with the rows of the products as Row, sorted on
// their bits [0, key_bits)
template <typename Row>
SparseVectorOut block_esc(const CSCMatrix& A, const SparseVector& x,
                          const int32_t* T, int32_t n, int key_bits) {
    // Expand and reduce in each thread block
    const int32_t n_blocks = (n + BLOCK_PRODUCTS - 1) / BLOCK_PRODUCTS;
    Buffer<Row> block_rows(n);
    Buffer<float> block_vals(n);
    Buffer<int32_t> offsets(n_blocks + 1);
    reduce_kernel<Row><<<n_blocks, REDUCE_THREADS, 0, DEFAULT_STREAM>>>(
        A, x, T, n, key_bits, block_rows.ptr, block_vals.ptr, offsets.ptr);
    CHECK_CUDA(cudaGetLastError());

    // The counts of the blocks to offsets. The offset of the entry for the
    // end is the number of reduced products.
    run_cub([&](void* temp, size_t& bytes) {
        return cub::DeviceScan::ExclusiveSum(temp, bytes, offsets.ptr,
                                             n_blocks + 1, DEFAULT_STREAM);
    });
    const int32_t n_reduced = read_scalar(offsets.ptr + n_blocks);

    // Compact
    Buffer<Row> rows(n_reduced);
    Buffer<float> vals(n_reduced);
    compact_kernel<Row>
        <<<num_round_blocks(n_reduced), BLOCK_SIZE, 0, DEFAULT_STREAM>>>(
            offsets.ptr, n_blocks, block_rows.ptr, block_vals.ptr, n_reduced,
            rows.ptr, vals.ptr);
    CHECK_CUDA(cudaGetLastError());

    // ESC on the reduced products. The slots of the thread blocks are the
    // second buffers.
    return sort_compress(rows.ptr, block_rows.ptr, vals.ptr, block_vals.ptr,
                         n_reduced, key_bits);
}

}  // namespace

SparseVectorOut spmspv_block_esc(const CSCMatrix& A, const SparseVector& x,
                                 bool min_bits) {
    Buffer<int32_t> T(x.nnz + 1);
    const int32_t n = partition(A, x, T.ptr);
    if (n == 0) {
        return {};
    }
    // Product indices are int32_t
    if (n > INT32_MAX - BLOCK_PRODUCTS) {
        throw std::length_error("Failed to launch kernel, too many products");
    }
    if (!min_bits) {
        return block_esc<uint32_t>(A, x, T.ptr, n, 32);
    }
    if (fits_uint16(A.m)) {
        return block_esc<uint16_t>(A, x, T.ptr, n, index_bits(A.m));
    }
    return block_esc<uint32_t>(A, x, T.ptr, n, index_bits(A.m));
}
