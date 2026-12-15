#include "block_esc.h"
#include "hash_table.h"

using namespace spgemm;

namespace {

// What decide_kernel writes for a thread block that sorts
const int32_t SORTS = -1;

// Thread b decides for thread block b, which sorts if a row has all its
// products in the block, and hashes otherwise. A block that hashes has at
// most two rows: one that starts before the block and one that ends after
// it. first_ends[b] is SORTS, or the number of products of the block in the
// row that starts before it.
__global__ void decide_kernel(const int32_t* R, int32_t m, int32_t n,
                              int32_t* first_ends) {
    const int32_t b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= num_product_blocks(n)) {
        return;
    }
    const int32_t begin = b * BLOCK_PRODUCTS;
    const int32_t end = cuda::std::min(begin + BLOCK_PRODUCTS, n);
    // The rows of the first and of the last product
    const int32_t first = find_offset(R, m, begin);
    const int32_t last = find_offset(R, m, first, end - 1);
    const bool first_open = R[first] < begin;
    const bool last_open = R[last + 1] > end;
    bool finished = !first_open && !last_open;
    if (first < last) {
        // The first row ends in the block and the last row starts in it. A
        // row between them has all its products in the block.
        finished = !first_open || !last_open || R[first + 1] < R[last];
    }
    const int32_t first_end =
        first_open ? cuda::std::min(R[first + 1], end) - begin : 0;
    first_ends[b] = finished ? SORTS : first_end;
}

// Reduced products of the first and of the last row of a thread block
// without a finished row
struct OpenCounts {
    int32_t first;
    int32_t last;
};

struct AddOpenCounts {
    __device__ OpenCounts operator()(const OpenCounts& a,
                                     const OpenCounts& b) const {
        return {a.first + b.first, a.last + b.last};
    }
};

// The shared memory of hash_block, for a thread block of Threads threads
template <typename Key, typename Val, int32_t Threads>
struct HashBlock {
    using Scan = cub::BlockScan<OpenCounts, Threads>;
    Table<Key, Val> table;
    typename Scan::TempStorage scan;
};

// The slots [begin, end) of a thread block that are in warp w of its slots,
// as a mask
__device__ uint32_t slots_mask(int32_t w, int32_t begin, int32_t end) {
    const int32_t size = WARP_SIZE;
    const int32_t lo = cuda::std::clamp(begin - w * size, 0, size);
    const int32_t hi = cuda::std::clamp(end - w * size, 0, size);
    const uint64_t below_hi = (uint64_t{1} << hi) - 1;
    const uint64_t below_lo = (uint64_t{1} << lo) - 1;
    return static_cast<uint32_t>(below_hi & ~below_lo);
}

// Expand and reduce as sort_block, for a thread block b without a finished
// row, with Threads threads: the block adds its products to a hash table in
// shared memory, and a used slot of the table is a reduced product. All of
// them are open, so ESC sorts them, and the block writes those of each row
// in any order.
//
// The products before first_end are of the first row, which starts before
// the block, and the others of the last row. The key of a product is 0 for
// the first row and 1 for the last, then its column in the low col_bits
// bits. Key is the type of the keys of the table, see Table.
//
// The masks and counts differ from the ones of sort_block, and have the same
// ranks where a row starts: the reduced products of the first row count for
// the slots from the start of the block, and those of the last row for the
// slots from first_end.
template <typename Key, typename Col, int32_t Threads, typename Val>
__device__ void hash_block(HashBlock<Key, Val, Threads>& shared,
                           CSRMatrix<Val> A, CSRMatrix<Val> B,
                           const int32_t* T, int32_t n,
                           int col_bits, int32_t b, int32_t first_end,
                           Reduced<Col, Val> out) {
    const int32_t rounds = BLOCK_PRODUCTS / Threads;
    const int32_t block_begin = b * BLOCK_PRODUCTS;
    shared.table.clear();
    __syncthreads();

    // Expand into the table, in rounds. A warp has consecutive products,
    // and in each round its threads take the next warpSize of them, one
    // each.
    const int32_t lane = threadIdx.x % warpSize;
    const int32_t warp_begin = block_begin + (threadIdx.x - lane) * rounds;
    // The nonzero of A of the product of the round before
    int32_t jp = 0;
    for (int32_t round = 0; round < rounds; round++) {
        const int32_t t = warp_begin + round * warpSize + lane;
        // The products of this round come after the last product of the
        // round before, so their searches start where its search ended
        const int32_t last_jp = __shfl_sync(0xffffffff, jp, warpSize - 1);
        if (t >= n) {
            continue;
        }
        jp = round == 0 ? find_offset(T, A.nnz, t)
                        : find_offset(T, A.nnz, last_jp, t);
        const Product<Val> product = get_product(A, B, T, jp, t);
        const Key row = t - block_begin < first_end ? 0 : 1;
        shared.table.add(row << col_bits | product.k, product.v);
    }
    __syncthreads();

    // Count the reduced products of each row in the slots of this thread.
    // The scan says how many are in the slots of the threads before, and in
    // the table.
    OpenCounts count{0, 0};
    for (int32_t slot = threadIdx.x; slot < TABLE_SLOTS; slot += Threads) {
        const Key held = shared.table.keys[slot];
        if (held != 0) {
            const bool last_row = (held - 1) >> col_bits != 0;
            count.first += last_row ? 0 : 1;
            count.last += last_row ? 1 : 0;
        }
    }
    OpenCounts before;
    OpenCounts total;
    typename HashBlock<Key, Val, Threads>::Scan(shared.scan)
        .ExclusiveScan(count, before, OpenCounts{0, 0}, AddOpenCounts{}, total);

    // Write the reduced products of the first row, then those of the last
    int32_t first = block_begin + before.first;
    int32_t last = block_begin + total.first + before.last;
    const Key col_mask = (Key{1} << col_bits) - 1;
    for (int32_t slot = threadIdx.x; slot < TABLE_SLOTS; slot += Threads) {
        const Key held = shared.table.keys[slot];
        if (held != 0) {
            const Key key = held - 1;
            const int32_t o = key >> col_bits != 0 ? last++ : first++;
            out.cols[o] = static_cast<Col>(key & col_mask);
            out.vals[o] = shared.table.sums[slot];
        }
    }
    const int32_t warp = block_begin / WARP_SIZE + threadIdx.x;
    if (threadIdx.x < BLOCK_WARPS && warp * WARP_SIZE < n) {
        const uint32_t mask =
            slots_mask(threadIdx.x, 0, total.first) |
            slots_mask(threadIdx.x, first_end, first_end + total.last);
        out.masks[warp] = mask;
        out.counts[warp] = cuda::std::popcount(mask);
    }
    if (threadIdx.x == 0) {
        out.set_counts(b, n, total.first, total.first + total.last, 0);
    }
}

// Both kinds of thread block in one kernel, see decide_kernel. A thread
// block has REDUCE_THREADS threads, and the shared memory of the larger of
// the two kinds.
template <typename Sort, typename Key, typename Col, bool NarrowKeys>
__global__ void adaptive_kernel(CSRMatrix<typename Sort::Val> A,
                                CSRMatrix<typename Sort::Val> B,
                                const int32_t* T, const int32_t* R, int32_t n,
                                int col_bits, int key_bits,
                                const int32_t* first_ends,
                                Reduced<Col, typename Sort::Val> out) {
    using Val = typename Sort::Val;
    __shared__ union {
        SortBlock<Sort, Col> sort;
        HashBlock<Key, Val, REDUCE_THREADS> hash;
    } shared;
    const int32_t first_end = first_ends[blockIdx.x];
    if (first_end == SORTS) {
        sort_block<Sort, Col, NarrowKeys>(shared.sort, A, B, T, R, n, col_bits,
                                          key_bits, blockIdx.x, out);
    } else {
        hash_block<Key, Col, REDUCE_THREADS>(shared.hash, A, B, T, n, col_bits,
                                             blockIdx.x, first_end, out);
    }
}

// The thread blocks that hash, see decide_kernel. The kernel has a thread
// block per thread block of products, and the ones that sort return.
template <typename Key, typename Col, typename Val>
__global__ void hash_blocks_kernel(CSRMatrix<Val> A, CSRMatrix<Val> B,
                                   const int32_t* T, int32_t n, int col_bits,
                                   const int32_t* first_ends,
                                   Reduced<Col, Val> out) {
    __shared__ HashBlock<Key, Val, HASH_THREADS> shared;
    const int32_t first_end = first_ends[blockIdx.x];
    if (first_end != SORTS) {
        hash_block<Key, Col, HASH_THREADS>(shared, A, B, T, n, col_bits,
                                           blockIdx.x, first_end, out);
    }
}

// The thread blocks that sort, as hash_blocks_kernel
template <typename Sort, typename Col, bool NarrowKeys>
__global__ void sort_blocks_kernel(CSRMatrix<typename Sort::Val> A,
                                   CSRMatrix<typename Sort::Val> B,
                                   const int32_t* T, const int32_t* R,
                                   int32_t n, int col_bits, int key_bits,
                                   const int32_t* first_ends,
                                   Reduced<Col, typename Sort::Val> out) {
    __shared__ SortBlock<Sort, Col> shared;
    if (first_ends[blockIdx.x] == SORTS) {
        sort_block<Sort, Col, NarrowKeys>(shared, A, B, T, R, n, col_bits,
                                          key_bits, blockIdx.x, out);
    }
}

// Block-ESC on n products, in which a thread block sorts or hashes. Sort,
// NarrowKeys, col_bits and key_bits are as in sort_block, Key as in
// hash_block, and Col is the type of the columns of the reduced products.
template <typename Sort, typename Key, typename Col, bool Merged,
          bool NarrowKeys>
CSRMatrixOut<typename Sort::Val> adaptive_esc(
    const CSRMatrix<typename Sort::Val>& A,
    const CSRMatrix<typename Sort::Val>& B, const int32_t* T, int32_t n,
    int col_bits, int key_bits) {
    using Val = typename Sort::Val;
    return reduce_esc<Col, false>(
        A, T, n,
        [&](const int32_t* R, int32_t n_blocks, Reduced<Col, Val> out) {
            Buffer<int32_t> first_ends(n_blocks);
            decide_kernel<<<num_blocks(n_blocks), BLOCK_SIZE, 0,
                            DEFAULT_STREAM>>>(R, A.m, n, first_ends.ptr);
            CHECK_CUDA(cudaGetLastError());
            if (Merged) {
                adaptive_kernel<Sort, Key, Col, NarrowKeys>
                    <<<n_blocks, REDUCE_THREADS, 0, DEFAULT_STREAM>>>(
                        A, B, T, R, n, col_bits, key_bits, first_ends.ptr, out);
            } else {
                hash_blocks_kernel<Key, Col, Val>
                    <<<n_blocks, HASH_THREADS, 0, DEFAULT_STREAM>>>(
                        A, B, T, n, col_bits, first_ends.ptr, out);
                CHECK_CUDA(cudaGetLastError());
                sort_blocks_kernel<Sort, Col, NarrowKeys>
                    <<<n_blocks, REDUCE_THREADS, 0, DEFAULT_STREAM>>>(
                        A, B, T, R, n, col_bits, key_bits, first_ends.ptr, out);
            }
            CHECK_CUDA(cudaGetLastError());
        });
}

}  // namespace

template <typename Val, bool Merged, bool NarrowKeys>
CSRMatrixOut<Val> spgemm_adaptive_esc(const CSRMatrix<Val>& A,
                                      const CSRMatrix<Val>& B) {
    Buffer<int32_t> T(A.nnz + 1);
    const int32_t n = partition(A, B, T.ptr);
    if (n == 0) {
        return no_products<Val>(A.m);
    }
    // Product indices are int32_t
    if (n > INT32_MAX - BLOCK_PRODUCTS) {
        throw std::length_error("Failed to launch kernel, too many products");
    }
    // The columns are below B.n, and without NarrowKeys only known to be
    // an int32_t
    const int col_bits = index_bits(NarrowKeys ? B.n : INT32_MAX);
    // A sort key has the bits of an offset in a thread block and of a
    // column. A key of a table has one bit for the row and the bits of a
    // column, and a slot holds a key + 1, which needs a type with more bits
    // than a key.
    const int key_bits = index_bits(BLOCK_PRODUCTS) + col_bits;
    const int table_bits = 1 + col_bits;
    if (table_bits < 16) {
        return adaptive_esc<RadixSort<uint32_t, Val>, uint16_t, uint16_t,
                            Merged, NarrowKeys>(A, B, T.ptr, n, col_bits,
                                                key_bits);
    }
    if (NarrowKeys && fits_uint16(B.n)) {
        return adaptive_esc<RadixSort<uint32_t, Val>, uint32_t, uint16_t,
                            Merged, NarrowKeys>(A, B, T.ptr, n, col_bits,
                                                key_bits);
    }
    if (key_bits <= 32) {
        return adaptive_esc<RadixSort<uint32_t, Val>, uint32_t, int32_t, Merged,
                            NarrowKeys>(A, B, T.ptr, n, col_bits, key_bits);
    }
    if (table_bits < 32) {
        return adaptive_esc<RadixSort<uint64_t, Val>, uint32_t, int32_t, Merged,
                            NarrowKeys>(A, B, T.ptr, n, col_bits, key_bits);
    }
    return adaptive_esc<RadixSort<uint64_t, Val>, unsigned long long, int32_t,
                        Merged, NarrowKeys>(A, B, T.ptr, n, col_bits, key_bits);
}

// The variants for float and for double
template CSRMatrixOut<float> spgemm_adaptive_esc<float, true, true>(
    const CSRMatrix<float>&, const CSRMatrix<float>&);
template CSRMatrixOut<float> spgemm_adaptive_esc<float, true, false>(
    const CSRMatrix<float>&, const CSRMatrix<float>&);
template CSRMatrixOut<float> spgemm_adaptive_esc<float, false, true>(
    const CSRMatrix<float>&, const CSRMatrix<float>&);
template CSRMatrixOut<float> spgemm_adaptive_esc<float, false, false>(
    const CSRMatrix<float>&, const CSRMatrix<float>&);
template CSRMatrixOut<double> spgemm_adaptive_esc<double, true, true>(
    const CSRMatrix<double>&, const CSRMatrix<double>&);
template CSRMatrixOut<double> spgemm_adaptive_esc<double, true, false>(
    const CSRMatrix<double>&, const CSRMatrix<double>&);
template CSRMatrixOut<double> spgemm_adaptive_esc<double, false, true>(
    const CSRMatrix<double>&, const CSRMatrix<double>&);
template CSRMatrixOut<double> spgemm_adaptive_esc<double, false, false>(
    const CSRMatrix<double>&, const CSRMatrix<double>&);
