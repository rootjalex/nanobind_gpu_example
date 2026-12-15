#pragma once

#include "esc.h"
#include "kernels/block_reduce.h"

// Sort and compress in one step, instead of the sort_compress of esc.h. The
// items are n products or reduced products in row order: the ones of row i
// are [R[i], R[i + 1]), and R has m + 1 entries. A thread block sorts whole
// rows in shared memory and adds the items with the same column, so the
// items of a row that it writes are the nonzeros of the row.

namespace spgemm {

// Items that a thread block sorts: ROUNDS per thread
const int32_t SORT_ITEMS = BLOCK_SIZE * ROUNDS;

// A thread block takes the rows that start in a window of WINDOW items. A
// row with at most WINDOW items is short, and the other rows are long.
const int32_t WINDOW = SORT_ITEMS / 2;

// Number of thread blocks for n items
inline uint32_t num_windows(int32_t n) {
    // Item indices are int32_t
    if (n > INT32_MAX - SORT_ITEMS) {
        throw std::length_error("Failed to launch kernel, too many items");
    }
    return (n + WINDOW - 1) / WINDOW;
}

// The offset of the first row that starts at item t or after it, or n
// without such a row
__device__ inline int32_t next_row(const int32_t* R, int32_t m, int32_t n,
                                   int32_t t) {
    if (t >= n) {
        return n;
    }
    const int32_t i = find_offset(R, m, t);
    return R[i] == t ? t : R[i + 1];
}

// Whether two sort keys are of different rows
struct DifferentRow {
    int col_bits;

    template <typename Key>
    __device__ bool operator()(Key a, Key b) const {
        return a >> col_bits != b >> col_bits;
    }
};

// The shared memory of sort_reduce_kernel
template <typename Key, typename Val>
struct SortReduceShared {
    using Sort = cub::BlockRadixSort<Key, BLOCK_SIZE, ROUNDS, Val>;
    using Discontinuity = cub::BlockDiscontinuity<Key, BLOCK_SIZE>;
    using Scan = cub::BlockScan<RunScan<Val>, BLOCK_SIZE>;
    // The steps use this one after the other
    union {
        typename Sort::TempStorage sort;
        typename Discontinuity::TempStorage discontinuity;
        typename Scan::TempStorage scan;
    } temp;
    // The items of the thread block
    int32_t begin;
    int32_t end;
    // Of the row that starts at each offset from `begin`: the number of
    // runs of the block before the row, and the number of runs of the row
    uint16_t row_first[SORT_ITEMS];
    uint16_t row_count[SORT_ITEMS];
};

// Sort and reduce the short rows. Thread block b takes the short rows that
// start in window b, the items [b WINDOW, (b + 1) WINDOW). They are fewer
// than SORT_ITEMS consecutive items. A long row ends after the window that
// it starts in, so it is the last row that starts there, and no thread
// block takes its items.
//
// The thread block sorts its items by row and column and sums each run. Run
// r of row i is the r-th nonzero of the row: its column and sum are written
// to item R[i] + r of cols and vals, and row_nnz[i] gets the number of runs
// of the row. A row without items gets nothing.
//
// The sort key of an item is the offset of the first item of its row from
// the first item of the block, then its column in the low col_bits bits.
// Key is an unsigned integer with index_bits(SORT_ITEMS) + col_bits bits or
// more, and the sort is on the bits that the keys of the block have.
template <typename Key, typename Col, typename Val>
__global__ void sort_reduce_kernel(const int32_t* R, int32_t m, int32_t n,
                                   int col_bits, Col* cols, Val* vals,
                                   int32_t* row_nnz) {
    __shared__ SortReduceShared<Key, Val> shared;
    if (threadIdx.x == 0) {
        const int32_t window = blockIdx.x * WINDOW;
        const int32_t window_end = cuda::std::min(window + WINDOW, n);
        shared.begin = next_row(R, m, n, window);
        shared.end = next_row(R, m, n, window_end);
        if (shared.begin < shared.end) {
            // The last row that starts in the window
            const int32_t i = find_offset(R, m, shared.end - 1);
            if (R[i + 1] - R[i] > WINDOW) {
                shared.end = R[i];
            }
        }
    }
    __syncthreads();
    const int32_t block_begin = shared.begin;
    const int32_t block_end = shared.end;
    const int32_t count = block_end - block_begin;
    if (count == 0) {
        return;
    }

    // Load, in ROUNDS rounds. A warp has consecutive items, and in each
    // round its threads take the next warpSize of them, one each.
    const int32_t lane = threadIdx.x % warpSize;
    const int32_t warp_begin = block_begin + (threadIdx.x - lane) * ROUNDS;
    Key keys[ROUNDS];
    Val values[ROUNDS];
    // The row that starts at the item of each round, or -1
    int32_t starts[ROUNDS];
    // The row of the item of the round before
    int32_t i = 0;
    for (int32_t round = 0; round < ROUNDS; round++) {
        const int32_t t = warp_begin + round * warpSize + lane;
        const int32_t last_i = __shfl_sync(0xffffffff, i, warpSize - 1);
        starts[round] = -1;
        if (t >= block_end) {
            // Past the last item. The key is of a row that starts after
            // the last item, which is after the keys of the items.
            keys[round] = static_cast<Key>(count) << col_bits;
            values[round] = 0;
            continue;
        }
        i = round == 0 ? find_offset(R, m, t) : find_offset(R, m, last_i, t);
        const int32_t row = R[i] - block_begin;
        keys[round] = static_cast<Key>(row) << col_bits | cols[t];
        values[round] = vals[t];
        if (t == R[i]) {
            starts[round] = i;
        }
    }

    // Sort. A thread then has ROUNDS consecutive items of the sorted order,
    // from `begin`. The largest offset in a key is `count`: the block has
    // fewer than SORT_ITEMS items, so it has a key past the last item.
    using Shared = SortReduceShared<Key, Val>;
    const int row_bits = cuda::std::bit_width(static_cast<uint32_t>(count));
    typename Shared::Sort(shared.temp.sort)
        .Sort(keys, values, 0, row_bits + col_bits);
    __syncthreads();
    const int32_t begin = threadIdx.x * ROUNDS;

    // Reduce: the last item of a run gets the sum of the run and the number
    // of runs up to it
    int32_t head[ROUNDS];
    int32_t tail[ROUNDS];
    typename Shared::Discontinuity(shared.temp.discontinuity)
        .FlagHeadsAndTails(head, tail, keys, cuda::std::not_equal_to<>{});
    __syncthreads();
    int32_t row_head[ROUNDS];
    int32_t row_tail[ROUNDS];
    typename Shared::Discontinuity(shared.temp.discontinuity)
        .FlagHeadsAndTails(row_head, row_tail, keys, DifferentRow{col_bits});
    __syncthreads();
    RunScan<Val> runs[ROUNDS];
    for (int32_t q = 0; q < ROUNDS; q++) {
        runs[q] = {head[q], values[q]};
    }
    typename Shared::Scan(shared.temp.scan)
        .InclusiveScan(runs, runs, AddRuns{});

    // The first item of a row is the first of a run, and says how many runs
    // are before the row
    for (int32_t q = 0; q < ROUNDS; q++) {
        if (begin + q < count && row_head[q]) {
            const int32_t row = static_cast<int32_t>(keys[q] >> col_bits);
            shared.row_first[row] = runs[q].count - 1;
        }
    }
    __syncthreads();

    // Write the runs. The items were all read before the sort.
    const Key col_mask = (Key{1} << col_bits) - 1;
    for (int32_t q = 0; q < ROUNDS; q++) {
        if (begin + q >= count || !tail[q]) {
            continue;
        }
        const int32_t row = static_cast<int32_t>(keys[q] >> col_bits);
        const int32_t r = runs[q].count - 1 - shared.row_first[row];
        cols[block_begin + row + r] = static_cast<Col>(keys[q] & col_mask);
        vals[block_begin + row + r] = runs[q].sum;
        // The last item of a row is the last of its last run
        if (row_tail[q]) {
            shared.row_count[row] = r + 1;
        }
    }
    __syncthreads();
    for (int32_t round = 0; round < ROUNDS; round++) {
        if (starts[round] >= 0) {
            const int32_t t = warp_begin + round * warpSize + lane;
            row_nnz[starts[round]] = shared.row_count[t - block_begin];
        }
    }
}

// Thread i writes the number of items of row i if the row is long, and zero
// if it is short. The entry after the last row is zero.
__global__ inline void long_rows_kernel(const int32_t* R, int32_t m,
                                        int32_t* lengths) {
    const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i <= m) {
        const int32_t length = i < m ? R[i + 1] - R[i] : 0;
        lengths[i] = length > WINDOW ? length : 0;
    }
}

// Copies the n_long items of the long rows, in order, in rounds: see
// ROUNDS. The ones of row i go to [long_R[i], long_R[i + 1]).
template <typename Col, typename Val>
__global__ void copy_long_kernel(const int32_t* R, const int32_t* long_R,
                                 int32_t m, const Col* cols, const Val* vals,
                                 int32_t n_long, Col* long_cols,
                                 Val* long_vals) {
    const int32_t thread = blockIdx.x * blockDim.x + threadIdx.x;
    const int32_t lane = thread % warpSize;
    const int32_t warp_begin = (thread - lane) * ROUNDS;
    // The row of the item of the round before
    int32_t i = 0;
    for (int32_t round = 0; round < ROUNDS; round++) {
        const int32_t o = warp_begin + round * warpSize + lane;
        const int32_t last_i = __shfl_sync(0xffffffff, i, warpSize - 1);
        if (o >= n_long) {
            continue;
        }
        i = round == 0 ? find_offset(long_R, m, o)
                       : find_offset(long_R, m, last_i, o);
        const int32_t t = R[i] + o - long_R[i];
        long_cols[o] = cols[t];
        long_vals[o] = vals[t];
    }
}

// Thread i writes the number of nonzeros of row i if the row is long. ranks
// are of count_sorted on the sorted items of the long rows.
__global__ inline void long_nnz_kernel(const int32_t* long_R, Ranks ranks,
                                       int32_t m, int32_t* row_nnz) {
    const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < m && long_R[i] < long_R[i + 1]) {
        row_nnz[i] = ranks.before(long_R[i + 1]) - ranks.before(long_R[i]);
    }
}

// Copies the nonzeros of the short rows to C, in rounds: see ROUNDS. The
// nonzeros of a short row i are the first items of the row, and pos has the
// offsets of the rows of C.
template <typename Col, typename Val>
__global__ void gather_short_kernel(const int32_t* R, const int32_t* pos,
                                    int32_t m, const Col* cols,
                                    const Val* vals, int32_t nnz, int32_t* crd,
                                    Val* val) {
    const int32_t thread = blockIdx.x * blockDim.x + threadIdx.x;
    const int32_t lane = thread % warpSize;
    const int32_t warp_begin = (thread - lane) * ROUNDS;
    // The row of the nonzero of the round before
    int32_t i = 0;
    for (int32_t round = 0; round < ROUNDS; round++) {
        const int32_t o = warp_begin + round * warpSize + lane;
        const int32_t last_i = __shfl_sync(0xffffffff, i, warpSize - 1);
        if (o >= nnz) {
            continue;
        }
        i = round == 0 ? find_offset(pos, m, o)
                       : find_offset(pos, m, last_i, o);
        if (R[i + 1] - R[i] <= WINDOW) {
            const int32_t t = R[i] + o - pos[i];
            crd[o] = cols[t];
            val[o] = vals[t];
        }
    }
}

// The nonzeros of a long row go to the entries of the row in C
struct LongPlace {
    const int32_t* long_R;
    int32_t m;
    // The offsets of the rows of C
    const int32_t* pos;
    // Of the sorted items of the long rows
    Ranks ranks;

    // The row of item t of the long rows
    __device__ int32_t row(int32_t t) const {
        return find_offset(long_R, m, t);
    }
    __device__ int32_t row(int32_t from, int32_t t) const {
        return find_offset(long_R, m, from, t);
    }

    __device__ int32_t operator()(int32_t i, int32_t o) const {
        return pos[i] + o - ranks.before(long_R[i]);
    }
    template <typename Col>
    __device__ int32_t col(Col col) const {
        return col;
    }
};

// Launches sort_reduce_kernel with the narrowest keys that fit
template <typename Col, typename Val>
void sort_reduce_short(const int32_t* R, int32_t m, int32_t n, int col_bits,
                       Col* cols, Val* vals, int32_t* row_nnz) {
    if (index_bits(SORT_ITEMS) + col_bits <= 32) {
        sort_reduce_kernel<uint32_t, Col, Val>
            <<<num_windows(n), BLOCK_SIZE, 0, DEFAULT_STREAM>>>(
                R, m, n, col_bits, cols, vals, row_nnz);
    } else {
        sort_reduce_kernel<unsigned long long, Col, Val>
            <<<num_windows(n), BLOCK_SIZE, 0, DEFAULT_STREAM>>>(
                R, m, n, col_bits, cols, vals, row_nnz);
    }
    CHECK_CUDA(cudaGetLastError());
}

// Sort and compress: C from the n items, whose columns have col_bits bits.
// The short rows are sorted and reduced in thread blocks, and the long rows
// as in sort_compress. cols and vals are overwritten.
template <typename Col, typename Val>
CSRMatrixOut<Val> sort_reduce_compress(Buffer<Col>& cols, Buffer<Val>& vals,
                                       int32_t n, int32_t m, const int32_t* R,
                                       int col_bits) {
    // The number of nonzeros of each row, then the offsets of the rows. The
    // entry after the last row has no nonzeros, so its offset is the total.
    Buffer<int32_t> C_pos(m + 1);
    CHECK_CUDA(cudaMemsetAsync(C_pos.ptr, 0, (m + 1) * sizeof(int32_t),
                               DEFAULT_STREAM));

    // The short rows
    sort_reduce_short(R, m, n, col_bits, cols.ptr, vals.ptr, C_pos.ptr);

    // The long rows: sort and count
    Buffer<int32_t> long_R(m + 1);
    long_rows_kernel<<<num_blocks(m + 1), BLOCK_SIZE, 0, DEFAULT_STREAM>>>(
        R, m, long_R.ptr);
    CHECK_CUDA(cudaGetLastError());
    run_cub([&](void* temp, size_t& bytes) {
        return cub::DeviceScan::ExclusiveSum(temp, bytes, long_R.ptr, m + 1,
                                             DEFAULT_STREAM);
    });
    const int32_t n_long = read_scalar(long_R.ptr + m);
    Buffer<Col> long_cols(n_long);
    Buffer<Val> long_vals(n_long);
    Buffer<uint32_t> long_masks(num_warps(n_long) + 1);
    Buffer<int32_t> long_offsets(num_warps(n_long) + 1);
    const Ranks long_ranks{long_masks.ptr, long_offsets.ptr};
    if (n_long > 0) {
        copy_long_kernel<Col, Val>
            <<<num_round_blocks(n_long), BLOCK_SIZE, 0, DEFAULT_STREAM>>>(
                R, long_R.ptr, m, cols.ptr, vals.ptr, n_long, long_cols.ptr,
                long_vals.ptr);
        CHECK_CUDA(cudaGetLastError());
        sort_rows(long_cols, long_vals, n_long, m, long_R.ptr);
        count_sorted(long_R.ptr, m, long_cols.ptr, n_long, long_masks.ptr,
                     long_offsets.ptr);
        long_nnz_kernel<<<num_blocks(m), BLOCK_SIZE, 0, DEFAULT_STREAM>>>(
            long_R.ptr, long_ranks, m, C_pos.ptr);
        CHECK_CUDA(cudaGetLastError());
    }

    run_cub([&](void* temp, size_t& bytes) {
        return cub::DeviceScan::ExclusiveSum(temp, bytes, C_pos.ptr, m + 1,
                                             DEFAULT_STREAM);
    });
    const int32_t nnz = read_scalar(C_pos.ptr + m);

    // C: the nonzeros of the short rows and of the long rows
    Buffer<int32_t> C_crd(nnz);
    Buffer<Val> C_val(nnz);
    if (n_long > 0) {
        CHECK_CUDA(
            cudaMemsetAsync(C_val.ptr, 0, nnz * sizeof(Val), DEFAULT_STREAM));
        emit_kernel<Col, Val, LongPlace>
            <<<num_round_blocks(n_long), BLOCK_SIZE, 0, DEFAULT_STREAM>>>(
                long_ranks, long_cols.ptr, long_vals.ptr, n_long,
                LongPlace{long_R.ptr, m, C_pos.ptr, long_ranks}, C_crd.ptr,
                C_val.ptr);
        CHECK_CUDA(cudaGetLastError());
    }
    gather_short_kernel<Col, Val>
        <<<num_round_blocks(nnz), BLOCK_SIZE, 0, DEFAULT_STREAM>>>(
            R, C_pos.ptr, m, cols.ptr, vals.ptr, nnz, C_crd.ptr, C_val.ptr);
    CHECK_CUDA(cudaGetLastError());

    return {C_pos.release(), C_crd.release(), C_val.release(), nnz};
}

}  // namespace spgemm
