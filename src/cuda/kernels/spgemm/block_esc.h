#pragma once

#include <cub/device/device_reduce.cuh>
#include <cub/device/device_scan.cuh>
#include <cuda/functional>
#include <cuda/iterator>

#include "esc.h"
#include "kernels/block_reduce.h"

// The parts of Block-ESC that its variants share: a thread block expands and
// reduces BLOCK_PRODUCTS consecutive products, the reduced products of the
// rows with all their products in one thread block are nonzeros of C, and
// the other reduced products go through ESC.

namespace spgemm {

// Warps of slots in the products of a thread block
const int32_t BLOCK_WARPS = BLOCK_PRODUCTS / WARP_SIZE;

// Where the thread blocks write. cols and vals have a slot per product,
// masks and counts an entry per warp of slots, and the others an entry per
// thread block and a last entry for the end. See sort_block for what a
// thread block writes.
template <typename Col, typename Val>
struct Reduced {
    Col* cols;
    Val* vals;
    uint32_t* masks;
    int32_t* counts;
    int32_t* open_first;
    int32_t* open_count;
    int32_t* finished_count;

    // Writes the counts of thread block b, which has `first` reduced
    // products of an open first row, `open` open ones and `finished`
    // finished ones. n is the number of products.
    __device__ void set_counts(int32_t b, int32_t n, int32_t first,
                               int32_t open, int32_t finished) const {
        open_first[b] = first;
        open_count[b] = open;
        finished_count[b] = finished;
        // The entry for the end, after the last block, has no reduced
        // products
        const int32_t n_blocks = num_product_blocks(n);
        if (b == n_blocks - 1) {
            open_first[n_blocks] = 0;
            open_count[n_blocks] = 0;
            finished_count[n_blocks] = 0;
        }
    }
};

// The shared memory of sort_block
template <typename Sort, typename Col>
struct SortBlock {
    using Discontinuity =
        cub::BlockDiscontinuity<typename Sort::Key, REDUCE_THREADS>;
    using Val = typename Sort::Val;
    using Scan = cub::BlockScan<RunScan<Val>, REDUCE_THREADS>;
    // The steps use this one after the other
    union {
        typename Sort::TempStorage sort;
        typename Discontinuity::TempStorage discontinuity;
        typename Scan::TempStorage scan;
    } temp;
    // The reduced products, and how many there are
    Col reduced_cols[BLOCK_PRODUCTS];
    Val reduced_vals[BLOCK_PRODUCTS];
    int32_t reduced;
    // Sorted products that are the last of their run
    uint32_t tails[BLOCK_WARPS];
    // The rows before first_end in the key are the open first row, and the
    // rows from last_row are the open last row
    int32_t first_end;
    int32_t last_row;
    // The largest offset in a key of the block
    int32_t max_row;
    // Reduced products of the open first row, and reduced products before
    // the open last row
    int32_t first_count;
    int32_t last_begin;
};

// Expand and reduce: thread block b, with REDUCE_THREADS threads, computes
// BLOCK_PRODUCTS consecutive products, sorts them by row and column, and
// sums each run. Run r of the
// block, in this order, is a reduced product. Its column and sum are
// written to slot r of the block in cols and vals, so the reduced products
// of a block are at the start of its slots.
//
// A row with all its products in one thread block is finished: its reduced
// products are its nonzeros. The other rows are open. A block has at most
// two open rows, the row of its first product and the row of its last
// product, and a row that is both counts as the first. open_first gets the
// number of reduced products of the open first row, open_count the number
// of all open ones, and finished_count the number of finished ones.
//
// masks and counts are of the products in sorted order, as in Ranks: the
// last product of each run is a nonzero. Their ranks say where the reduced
// products of a row start.
//
// The sort key of a product is the offset in the thread block of the first
// product of its row, then its column in the low col_bits bits. The products
// of a row are consecutive, so this is the order by row and column. A key
// has at most key_bits bits, and Sort::Key is an unsigned integer with at
// least as many. Sort is MergeSort or RadixSort, and the values are of type
// Sort::Val. Col is the type of the columns of the reduced products, as in
// esc.h.
//
// With NarrowKeys, the sort is on the bits that the keys of the thread block
// have: the largest offset in a key is the one of the row of the last
// product, so a block with products of one row sorts on col_bits bits.
// Without, the sort is on key_bits bits.
template <typename Sort, typename Col, bool NarrowKeys>
__device__ void sort_block(SortBlock<Sort, Col>& shared,
                           CSRMatrix<typename Sort::Val> A,
                           CSRMatrix<typename Sort::Val> B, const int32_t* T,
                           const int32_t* R, int32_t n, int col_bits,
                           int key_bits, int32_t b,
                           Reduced<Col, typename Sort::Val> out) {
    using Key = typename Sort::Key;
    using Val = typename Sort::Val;
    const int32_t block_begin = b * BLOCK_PRODUCTS;
    const int32_t block_end = cuda::std::min(block_begin + BLOCK_PRODUCTS, n);
    if (threadIdx.x < BLOCK_WARPS) {
        shared.tails[threadIdx.x] = 0;
    }
    if (threadIdx.x == 0) {
        shared.first_count = 0;
        shared.last_begin = 0;
    }

    // Expand, in ROUNDS rounds. A warp has consecutive products, and in
    // each round its threads take the next warpSize of them, one each.
    const int32_t lane = threadIdx.x % warpSize;
    const int32_t warp_begin = block_begin + (threadIdx.x - lane) * ROUNDS;
    Key keys[ROUNDS];
    Val values[ROUNDS];
    // The nonzero of A and the row of the product of the round before
    int32_t jp = 0;
    int32_t i = 0;
    for (int32_t round = 0; round < ROUNDS; round++) {
        const int32_t t = warp_begin + round * warpSize + lane;
        // The products of this round come after the last product of the
        // round before, so their searches start where its searches ended
        const int32_t last_jp = __shfl_sync(0xffffffff, jp, warpSize - 1);
        const int32_t last_i = __shfl_sync(0xffffffff, i, warpSize - 1);
        if (t >= n) {
            // Past the last product. The key is of a row that starts
            // after the last product, which is after the keys of the
            // products.
            keys[round] = static_cast<Key>(n - block_begin) << col_bits;
            values[round] = 0;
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
        const int32_t row = cuda::std::max(R[i], block_begin) - block_begin;
        keys[round] = static_cast<Key>(row) << col_bits | product.k;
        values[round] = product.v;

        // The row of the first product is open if it starts before the
        // block. The row of the last product is open if it ends after the
        // block, and is not the first row.
        if (t == block_begin) {
            shared.first_end = R[i] < block_begin ? 1 : 0;
        }
        if (t == block_end - 1) {
            const bool open = R[i] >= block_begin && R[i + 1] > block_end;
            shared.last_row = open ? row : BLOCK_PRODUCTS;
            // A block with fewer than BLOCK_PRODUCTS products has keys
            // past the last product
            const int32_t products = block_end - block_begin;
            shared.max_row = products < BLOCK_PRODUCTS ? products : row;
        }
    }
    __syncthreads();

    // Sort. A thread then has ROUNDS consecutive products of the sorted
    // order, from `begin`.
    const int row_bits =
        cuda::std::bit_width(static_cast<uint32_t>(shared.max_row));
    Sort::sort(shared.temp.sort, keys, values,
               NarrowKeys ? row_bits + col_bits : key_bits);
    __syncthreads();
    const int32_t begin = threadIdx.x * ROUNDS;

    // Reduce: the last product of a run gets the sum of the run and the
    // number of runs up to it
    int32_t head[ROUNDS];
    int32_t tail[ROUNDS];
    typename SortBlock<Sort, Col>::Discontinuity(shared.temp.discontinuity)
        .FlagHeadsAndTails(head, tail, keys, cuda::std::not_equal_to<>{});
    __syncthreads();
    RunScan<Val> runs[ROUNDS];
    for (int32_t q = 0; q < ROUNDS; q++) {
        runs[q] = {head[q], values[q]};
    }
    typename SortBlock<Sort, Col>::Scan(shared.temp.scan)
        .InclusiveScan(runs, runs, AddRuns{});

    // Put the reduced products in shared memory, in order
    const Key col_mask = (Key{1} << col_bits) - 1;
    uint32_t mask = 0;
    for (int32_t q = 0; q < ROUNDS; q++) {
        if (block_begin + begin + q >= block_end || !tail[q]) {
            continue;
        }
        const int32_t r = runs[q].count - 1;
        shared.reduced_cols[r] = static_cast<Col>(keys[q] & col_mask);
        shared.reduced_vals[r] = runs[q].sum;
        mask |= 1u << q;
        // The reduced products are in row order, so the last one of the
        // rows before a row says how many there are
        const int32_t row = static_cast<int32_t>(keys[q] >> col_bits);
        if (row < shared.first_end) {
            atomicMax(&shared.first_count, r + 1);
        }
        if (row < shared.last_row) {
            atomicMax(&shared.last_begin, r + 1);
        }
        if (block_begin + begin + q == block_end - 1) {
            shared.reduced = r + 1;
        }
    }
    // The products of a thread are in one warp of slots
    atomicOr(&shared.tails[begin / WARP_SIZE], mask << (begin % WARP_SIZE));
    __syncthreads();

    // Write the reduced products, in ROUNDS rounds. In each round the
    // threads of the block take consecutive ones.
    for (int32_t round = 0; round < ROUNDS; round++) {
        const int32_t r = round * REDUCE_THREADS + threadIdx.x;
        if (r < shared.reduced) {
            out.cols[block_begin + r] = shared.reduced_cols[r];
            out.vals[block_begin + r] = shared.reduced_vals[r];
        }
    }
    const int32_t warp = block_begin / WARP_SIZE + threadIdx.x;
    if (threadIdx.x < BLOCK_WARPS && warp * WARP_SIZE < n) {
        out.masks[warp] = shared.tails[threadIdx.x];
        out.counts[warp] = cuda::std::popcount(shared.tails[threadIdx.x]);
    }
    if (threadIdx.x == 0) {
        out.set_counts(b, n, shared.first_count,
                       shared.first_count + shared.reduced - shared.last_begin,
                       shared.last_begin - shared.first_count);
    }
}

// Where the reduced products of the thread blocks are. The reduced products
// of a block are in row order: those of its open first row, those of its
// finished rows, then those of its open last row. The open reduced products
// of all blocks, in this order, are in row order, and so are the finished
// ones.
struct Blocks {
    int32_t n_blocks;
    // One entry per thread block, and a last entry for the end: the reduced
    // products of the open first row of the block, and the numbers of open
    // and of finished reduced products before the block
    const int32_t* open_first;
    const int32_t* open_offset;
    const int32_t* finished_offset;

    // Number of open reduced products before the finished ones of block b
    __device__ int32_t open_before(int32_t b) const {
        return open_offset[b] + open_first[b];
    }

    // Slot of the open reduced product o of block b, counted from the first
    // open one of the block
    __device__ int32_t open_slot(int32_t b, int32_t o) const {
        // The ones of the last row are after the finished ones
        const int32_t finished = finished_offset[b + 1] - finished_offset[b];
        return b * BLOCK_PRODUCTS + (o < open_first[b] ? o : o + finished);
    }

    // Slot of the finished reduced product o of block b, counted from the
    // first finished one of the block
    __device__ int32_t finished_slot(int32_t b, int32_t o) const {
        return b * BLOCK_PRODUCTS + open_first[b] + o;
    }
};

// Thread i writes the number of open reduced products before row i
__global__ inline void open_rows_kernel(const int32_t* R, Blocks blocks,
                                        int32_t m, int32_t* open_R) {
    const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i <= m) {
        // No row starts in the open first row of a block
        open_R[i] = blocks.open_before(R[i] / BLOCK_PRODUCTS);
    }
}

// Copies the n_open open reduced products from the slots of the thread
// blocks, in order, in rounds: see ROUNDS
template <typename Col, typename Val>
__global__ void compact_kernel(Blocks blocks, const Col* block_cols,
                               const Val* block_vals, int32_t n_open,
                               Col* cols, Val* vals) {
    const int32_t thread = blockIdx.x * blockDim.x + threadIdx.x;
    const int32_t lane = thread % warpSize;
    const int32_t warp_begin = (thread - lane) * ROUNDS;
    // The thread block of the reduced product of the round before
    int32_t b = 0;
    for (int32_t round = 0; round < ROUNDS; round++) {
        const int32_t o = warp_begin + round * warpSize + lane;
        const int32_t last_b = __shfl_sync(0xffffffff, b, warpSize - 1);
        if (o >= n_open) {
            continue;
        }
        b = round == 0
                ? find_offset(blocks.open_offset, blocks.n_blocks, o)
                : find_offset(blocks.open_offset, blocks.n_blocks, last_b, o);
        const int32_t t = blocks.open_slot(b, o - blocks.open_offset[b]);
        cols[o] = block_cols[t];
        vals[o] = block_vals[t];
    }
}

// Number of thread blocks that row i has products in
struct RowRuns {
    const int32_t* R;

    __device__ int32_t operator()(int32_t i) const {
        if (R[i] == R[i + 1]) {
            return 0;
        }
        return (R[i + 1] - 1) / BLOCK_PRODUCTS - R[i] / BLOCK_PRODUCTS + 1;
    }
};

// One pass of the merge of the runs of the open rows, in rounds: see ROUNDS.
// The open reduced products of a row are one run per thread block that the
// row has products in, and a run is sorted by column. Before pass p, every
// group of 2^p runs of a row is sorted, with the groups counted from the
// first run of the row. The pass merges each pair of groups: a reduced
// product goes after the ones of its group before it and after the ones of
// the other group of the pair that sort before it, which a search counts.
// Reduced products with the same column keep the order of the runs.
//
// A row with k runs is sorted after bit_width(k - 1) passes. No later pass
// writes its reduced products, except for one copy if they are not in the
// buffers that the last of the `passes` passes writes.
template <typename Col, typename Val>
__global__ void merge_pass_kernel(const int32_t* R, const int32_t* open_R,
                                  int32_t m, Blocks blocks, int32_t n_open,
                                  int32_t pass, int32_t passes,
                                  const Col* cols, const Val* vals,
                                  Col* out_cols, Val* out_vals) {
    const int32_t thread = blockIdx.x * blockDim.x + threadIdx.x;
    const int32_t lane = thread % warpSize;
    const int32_t warp_begin = (thread - lane) * ROUNDS;
    // The row of the reduced product of the round before
    int32_t i = 0;
    for (int32_t round = 0; round < ROUNDS; round++) {
        const int32_t o = warp_begin + round * warpSize + lane;
        const int32_t last_i = __shfl_sync(0xffffffff, i, warpSize - 1);
        if (o >= n_open) {
            continue;
        }
        i = round == 0 ? find_offset(open_R, m, o)
                       : find_offset(open_R, m, last_i, o);
        // Run j of the row is of thread block first + j
        const int32_t first = R[i] / BLOCK_PRODUCTS;
        const int32_t runs = (R[i + 1] - 1) / BLOCK_PRODUCTS - first + 1;
        const int32_t sorted_after =
            cuda::std::bit_width(static_cast<uint32_t>(runs - 1));
        if (pass > sorted_after ||
            (pass == sorted_after && (passes - pass) % 2 == 0)) {
            continue;
        }
        int32_t to = o;
        if (pass < sorted_after) {
            // Where run j of the row starts. Run `runs` is the end.
            const auto run_begin = [&](int32_t j) {
                if (j == 0) {
                    return open_R[i];
                }
                return j < runs ? blocks.open_offset[first + j] : open_R[i + 1];
            };
            const int32_t b =
                find_offset(blocks.open_offset, blocks.n_blocks, first, o);
            const int32_t group = (b - first) >> pass;
            const Col col = cols[o];
            if (group % 2 == 0) {
                // The ones of the next group with a smaller column go
                // before it
                const Col* begin = cols + run_begin((group + 1) << pass);
                const Col* end = cols + run_begin((group + 2) << pass);
                to += cuda::std::lower_bound(begin, end, col) - begin;
            } else {
                // The ones of the group before with a larger column go
                // after it
                const Col* begin = cols + run_begin((group - 1) << pass);
                const Col* end = cols + run_begin(group << pass);
                to -= end - cuda::std::upper_bound(begin, end, col);
            }
        }
        out_cols[to] = cols[o];
        out_vals[to] = vals[o];
    }
}

// Sorts the n_open open reduced products of each row by column, with a
// merge of the runs of the row. cols and vals hold the sorted reduced
// products afterwards.
template <typename Col, typename Val>
void merge_runs(Buffer<Col>& cols, Buffer<Val>& vals, int32_t n_open,
                const int32_t* R, const int32_t* open_R, int32_t m,
                Blocks blocks) {
    // A pass halves the runs of a row, so the row with the most runs says
    // how many passes there are
    Buffer<int32_t> max_runs(1);
    run_cub([&](void* temp, size_t& bytes) {
        return cub::DeviceReduce::TransformReduce(
            temp, bytes, cuda::counting_iterator<int32_t>(0), max_runs.ptr, m,
            cuda::maximum<>{}, RowRuns{R}, 0, DEFAULT_STREAM);
    });
    const int32_t passes = cuda::std::bit_width(
        static_cast<uint32_t>(read_scalar(max_runs.ptr) - 1));

    // A pass reads one pair of buffers and writes the other
    Buffer<Col> cols_alt(n_open);
    Buffer<Val> vals_alt(n_open);
    for (int32_t pass = 0; pass < passes; pass++) {
        merge_pass_kernel<Col, Val>
            <<<num_round_blocks(n_open), BLOCK_SIZE, 0, DEFAULT_STREAM>>>(
                R, open_R, m, blocks, n_open, pass, passes, cols.ptr, vals.ptr,
                cols_alt.ptr, vals_alt.ptr);
        CHECK_CUDA(cudaGetLastError());
        std::swap(cols.ptr, cols_alt.ptr);
        std::swap(vals.ptr, vals_alt.ptr);
    }
}

// Copies the n_finished finished reduced products from the slots of the
// thread blocks to C, in rounds: see ROUNDS. open_ranks are of the nonzeros
// of the open rows.
template <typename Col, typename Val>
__global__ void finished_kernel(Blocks blocks, Ranks open_ranks,
                                const Col* block_cols, const Val* block_vals,
                                int32_t n_finished, int32_t* crd, Val* val) {
    const int32_t thread = blockIdx.x * blockDim.x + threadIdx.x;
    const int32_t lane = thread % warpSize;
    const int32_t warp_begin = (thread - lane) * ROUNDS;
    // The thread block of the reduced product of the round before
    int32_t b = 0;
    for (int32_t round = 0; round < ROUNDS; round++) {
        const int32_t f = warp_begin + round * warpSize + lane;
        const int32_t last_b = __shfl_sync(0xffffffff, b, warpSize - 1);
        if (f >= n_finished) {
            continue;
        }
        b = round == 0 ? find_offset(blocks.finished_offset, blocks.n_blocks, f)
                       : find_offset(blocks.finished_offset, blocks.n_blocks,
                                     last_b, f);
        const int32_t t =
            blocks.finished_slot(b, f - blocks.finished_offset[b]);
        // Before it in C are the finished reduced products before it, and
        // the nonzeros of the open rows before the finished rows of its
        // block
        const int32_t o = f + open_ranks.before(blocks.open_before(b));
        crd[o] = block_cols[t];
        val[o] = block_vals[t];
    }
}

// The nonzeros of C in row order are the finished reduced products and the
// nonzeros of the open rows. A nonzero of an open row comes after the
// finished reduced products before its row.
struct AfterFinished {
    const int32_t* R;
    // Of the slots of the thread blocks
    Ranks ranks;
    const int32_t* open_R;
    int32_t m;

    // The row of the open reduced product t
    __device__ int32_t row(int32_t t) const {
        return find_offset(open_R, m, t);
    }
    __device__ int32_t row(int32_t from, int32_t t) const {
        return find_offset(open_R, m, from, t);
    }

    __device__ int32_t operator()(int32_t i, int32_t o) const {
        return o + ranks.before(R[i]) - open_R[i];
    }
    template <typename Col>
    __device__ int32_t col(Col col) const {
        return col;
    }
};

// Thread i writes the offset of row i of C
__global__ inline void row_offsets_kernel(const int32_t* R, Ranks ranks,
                                          const int32_t* open_R,
                                          Ranks open_ranks, int32_t m,
                                          int32_t* pos) {
    const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i <= m) {
        // The finished reduced products and the nonzeros of the open rows
        // before the row
        pos[i] = ranks.before(R[i]) - open_R[i] + open_ranks.before(open_R[i]);
    }
}

// Block-ESC on n products. reduce(R, n_blocks, out) launches the kernels
// that expand and reduce the n_blocks thread blocks, which write to `out` as
// sort_block does. Col is the type of the columns of the reduced products.
//
// With MergeRuns, the open reduced products of a row are sorted with a merge
// of the runs of its thread blocks, so every thread block must write the
// reduced products of a row in the order of their columns. Without, they
// are sorted as in ESC.
template <typename Col, bool MergeRuns, typename Val, typename Reduce>
CSRMatrixOut<Val> reduce_esc(const CSRMatrix<Val>& A, const int32_t* T,
                             int32_t n, Reduce reduce) {
    Buffer<int32_t> R(A.m + 1);
    row_products(A, T, R.ptr);

    // Expand and reduce in each thread block
    const int32_t n_blocks = num_product_blocks(n);
    Buffer<Col> block_cols(n);
    Buffer<Val> block_vals(n);
    Buffer<uint32_t> masks(num_warps(n) + 1);
    Buffer<int32_t> offsets(num_warps(n) + 1);
    Buffer<int32_t> open_first(n_blocks + 1);
    Buffer<int32_t> open_offset(n_blocks + 1);
    Buffer<int32_t> finished_offset(n_blocks + 1);
    reduce(R.ptr, n_blocks,
           Reduced<Col, Val>{block_cols.ptr, block_vals.ptr, masks.ptr,
                             offsets.ptr, open_first.ptr, open_offset.ptr,
                             finished_offset.ptr});
    sum_counts(masks.ptr, offsets.ptr, n);
    const Ranks ranks{masks.ptr, offsets.ptr};

    // The counts of the blocks to offsets. The offset of the entry for the
    // end is the number of reduced products.
    for (int32_t* counts : {open_offset.ptr, finished_offset.ptr}) {
        run_cub([&](void* temp, size_t& bytes) {
            return cub::DeviceScan::ExclusiveSum(temp, bytes, counts,
                                                 n_blocks + 1, DEFAULT_STREAM);
        });
    }
    const int32_t n_open = read_scalar(open_offset.ptr + n_blocks);
    const int32_t n_finished = read_scalar(finished_offset.ptr + n_blocks);
    const Blocks blocks{n_blocks, open_first.ptr, open_offset.ptr,
                        finished_offset.ptr};

    // ESC on the reduced products of the open rows: the ones of row i are
    // [open_R[i], open_R[i + 1])
    Buffer<int32_t> open_R(A.m + 1);
    open_rows_kernel<<<num_blocks(A.m + 1), BLOCK_SIZE, 0, DEFAULT_STREAM>>>(
        R.ptr, blocks, A.m, open_R.ptr);
    CHECK_CUDA(cudaGetLastError());
    Buffer<Col> open_cols(n_open);
    Buffer<Val> open_vals(n_open);
    Buffer<uint32_t> open_masks(num_warps(n_open) + 1);
    Buffer<int32_t> open_offsets(num_warps(n_open) + 1);
    const Ranks open_ranks{open_masks.ptr, open_offsets.ptr};
    int32_t open_nnz;
    if (n_open == 0) {
        sum_counts(open_masks.ptr, open_offsets.ptr, 0);
        open_nnz = 0;
    } else {
        compact_kernel<Col, Val>
            <<<num_round_blocks(n_open), BLOCK_SIZE, 0, DEFAULT_STREAM>>>(
                blocks, block_cols.ptr, block_vals.ptr, n_open, open_cols.ptr,
                open_vals.ptr);
        CHECK_CUDA(cudaGetLastError());
        if constexpr (MergeRuns) {
            merge_runs(open_cols, open_vals, n_open, R.ptr, open_R.ptr, A.m,
                       blocks);
        } else {
            sort_rows(open_cols, open_vals, n_open, A.m, open_R.ptr);
        }
        open_nnz = count_sorted(open_R.ptr, A.m, open_cols.ptr, n_open,
                                open_masks.ptr, open_offsets.ptr);
    }

    // C: the finished reduced products and the nonzeros of the open rows
    const int32_t nnz = n_finished + open_nnz;
    Buffer<int32_t> C_crd(nnz);
    Buffer<Val> C_val(nnz);
    if (n_open > 0) {
        CHECK_CUDA(
            cudaMemsetAsync(C_val.ptr, 0, nnz * sizeof(Val), DEFAULT_STREAM));
        emit_kernel<Col, Val, AfterFinished>
            <<<num_round_blocks(n_open), BLOCK_SIZE, 0, DEFAULT_STREAM>>>(
                open_ranks, open_cols.ptr, open_vals.ptr, n_open,
                AfterFinished{R.ptr, ranks, open_R.ptr, A.m}, C_crd.ptr,
                C_val.ptr);
        CHECK_CUDA(cudaGetLastError());
    }
    if (n_finished > 0) {
        finished_kernel<Col, Val>
            <<<num_round_blocks(n_finished), BLOCK_SIZE, 0, DEFAULT_STREAM>>>(
                blocks, open_ranks, block_cols.ptr, block_vals.ptr, n_finished,
                C_crd.ptr, C_val.ptr);
        CHECK_CUDA(cudaGetLastError());
    }

    Buffer<int32_t> C_pos(A.m + 1);
    row_offsets_kernel<<<num_blocks(A.m + 1), BLOCK_SIZE, 0, DEFAULT_STREAM>>>(
        R.ptr, ranks, open_R.ptr, open_ranks, A.m, C_pos.ptr);
    CHECK_CUDA(cudaGetLastError());

    return {C_pos.release(), C_crd.release(), C_val.release(), nnz};
}

}  // namespace spgemm
