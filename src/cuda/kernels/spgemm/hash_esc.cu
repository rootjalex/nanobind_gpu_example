#include "hash_table.h"
#include "sort_reduce.h"

using namespace spgemm;

namespace {

// Products of each thread of hash_kernel
const int32_t HASH_ROUNDS = BLOCK_PRODUCTS / HASH_THREADS;

// One count per slot of a thread block. A count is at most BLOCK_PRODUCTS,
// so a word holds two counts of 16 bits, which halves the shared memory.
struct Counts {
    uint32_t words[BLOCK_PRODUCTS / 2];

    // One, at the bits of the count of `slot` in its word
    __device__ static uint32_t one(int32_t slot) {
        return 1u << (16 * (slot % 2));
    }

    __device__ int32_t at(int32_t slot) const {
        return words[slot / 2] >> (16 * (slot % 2)) & 0xffff;
    }

    // Adds one to the count of `slot`
    __device__ void add(int32_t slot) {
        atomicAdd(&words[slot / 2], one(slot));
    }

    // Takes one from the count of `slot`, and returns the count before
    __device__ int32_t take(int32_t slot) {
        const uint32_t word = atomicSub(&words[slot / 2], one(slot));
        return word >> (16 * (slot % 2)) & 0xffff;
    }
};

// Expand and reduce: a thread block computes BLOCK_PRODUCTS consecutive
// products and adds them to a hash table in shared memory. A used slot of
// the table is a reduced product: the sum of the products of the block with
// the same row and column.
//
// The key of a product is the offset in the thread block of the first product
// of its row, then its column in the low col_bits bits, as in Block-ESC. Key
// is the type of the keys of the table, see Table. Col is the type of the
// columns of the reduced products, as in esc.h.
//
// The products of a row are consecutive slots of the block in cols and vals,
// and the reduced products of the row are written to the first of them, in
// any order. So the reduced products are in row order, and the columns of a
// row are in no order. masks and counts are of the slots that hold a reduced
// product, as in Ranks.
template <typename Key, typename Col, typename Val>
__global__ void hash_kernel(CSRMatrix<Val> A, CSRMatrix<Val> B,
                            const int32_t* T, const int32_t* R, int32_t n,
                            int col_bits, Col* cols, Val* vals,
                            uint32_t* masks, int32_t* counts) {
    __shared__ Table<Key, Val> table;
    // The number of reduced products of each row, at the offset in the block
    // of the first product of the row
    __shared__ Counts row_counts;

    table.clear();
    for (int32_t w = threadIdx.x; w < BLOCK_PRODUCTS / 2; w += blockDim.x) {
        row_counts.words[w] = 0;
    }
    __syncthreads();

    // Expand into the table, in HASH_ROUNDS rounds. A warp has consecutive
    // products, and in each round its threads take the next warpSize of
    // them, one each.
    const int32_t block_begin = blockIdx.x * BLOCK_PRODUCTS;
    const int32_t lane = threadIdx.x % warpSize;
    const int32_t warp_begin = block_begin + (threadIdx.x - lane) * HASH_ROUNDS;
    // The offset in the block of the first product of the row of each
    // product of the thread
    int32_t rows[HASH_ROUNDS] = {};
    // The nonzero of A and the row of the product of the round before
    int32_t jp = 0;
    int32_t i = 0;
    for (int32_t round = 0; round < HASH_ROUNDS; round++) {
        const int32_t t = warp_begin + round * warpSize + lane;
        // The products of this round come after the last product of the
        // round before, so their searches start where its searches ended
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
        const int32_t row = cuda::std::max(R[i], block_begin) - block_begin;
        rows[round] = row;
        const Key key = static_cast<Key>(row) << col_bits | product.k;
        // A new key is a new reduced product of the row
        if (table.add(key, product.v)) {
            row_counts.add(row);
        }
    }
    __syncthreads();

    // The first slots of each row hold its reduced products
    for (int32_t round = 0; round < HASH_ROUNDS; round++) {
        const int32_t t = warp_begin + round * warpSize + lane;
        const int32_t row = rows[round];
        const bool reduced =
            t < n && t - block_begin - row < row_counts.at(row);
        const uint32_t mask = __ballot_sync(0xffffffff, reduced);
        if (lane == 0 && t < n) {
            masks[t / warpSize] = mask;
            counts[t / warpSize] = cuda::std::popcount(mask);
        }
    }
    __syncthreads();

    // Write the reduced products. Each takes the last free slot of its row.
    const Key col_mask = (Key{1} << col_bits) - 1;
    for (int32_t slot = threadIdx.x; slot < TABLE_SLOTS; slot += blockDim.x) {
        if (table.keys[slot] != 0) {
            const Key key = table.keys[slot] - 1;
            const int32_t row = static_cast<int32_t>(key >> col_bits);
            const int32_t o = block_begin + row + row_counts.take(row) - 1;
            cols[o] = static_cast<Col>(key & col_mask);
            vals[o] = table.sums[slot];
        }
    }
}

// Copies the n_reduced reduced products from the slots of hash_kernel, in
// order, in rounds: see ROUNDS. ranks are of the n_warps warps of slots.
template <typename Col, typename Val>
__global__ void compact_kernel(Ranks ranks, int32_t n_warps,
                               const Col* block_cols, const Val* block_vals,
                               int32_t n_reduced, Col* cols, Val* vals) {
    const int32_t thread = blockIdx.x * blockDim.x + threadIdx.x;
    const int32_t lane = thread % warpSize;
    const int32_t warp_begin = (thread - lane) * ROUNDS;
    // The warp of slots of the reduced product of the round before
    int32_t w = 0;
    for (int32_t round = 0; round < ROUNDS; round++) {
        const int32_t o = warp_begin + round * warpSize + lane;
        const int32_t last_w = __shfl_sync(0xffffffff, w, warpSize - 1);
        if (o >= n_reduced) {
            continue;
        }
        w = round == 0 ? find_offset(ranks.offsets, n_warps, o)
                       : find_offset(ranks.offsets, n_warps, last_w, o);
        // The slot of the (o - offsets[w])-th reduced product of the warp
        const int32_t t =
            w * warpSize + __fns(ranks.masks[w], 0, o - ranks.offsets[w] + 1);
        cols[o] = block_cols[t];
        vals[o] = block_vals[t];
    }
}

// Hash-ESC on n products, with the keys of the hash tables as Key and the
// columns of the reduced products as Col. The columns have col_bits bits.
// With SortReduce, the sort and the compression of the reduced products are
// one step, see sort_reduce.h.
template <typename Key, typename Col, bool SortReduce, typename Val>
CSRMatrixOut<Val> hash_esc(const CSRMatrix<Val>& A, const CSRMatrix<Val>& B,
                           const int32_t* T, int32_t n, int col_bits) {
    Buffer<int32_t> R(A.m + 1);
    row_products(A, T, R.ptr);

    // Expand and reduce in each thread block
    const int32_t n_blocks = num_product_blocks(n);
    Buffer<Col> block_cols(n);
    Buffer<Val> block_vals(n);
    Buffer<uint32_t> masks(num_warps(n) + 1);
    Buffer<int32_t> offsets(num_warps(n) + 1);
    hash_kernel<Key, Col, Val><<<n_blocks, HASH_THREADS, 0, DEFAULT_STREAM>>>(
        A, B, T, R.ptr, n, col_bits, block_cols.ptr, block_vals.ptr, masks.ptr,
        offsets.ptr);
    CHECK_CUDA(cudaGetLastError());
    sum_counts(masks.ptr, offsets.ptr, n);
    const Ranks ranks{masks.ptr, offsets.ptr};
    const int32_t n_reduced = read_scalar(offsets.ptr + num_warps(n));

    // The reduced products without the slots between them: the ones of row i
    // are [reduced_R[i], reduced_R[i + 1])
    Buffer<int32_t> reduced_R(A.m + 1);
    row_offsets_kernel<<<num_blocks(A.m + 1), BLOCK_SIZE, 0, DEFAULT_STREAM>>>(
        R.ptr, ranks, A.m, reduced_R.ptr);
    CHECK_CUDA(cudaGetLastError());
    Buffer<Col> cols(n_reduced);
    Buffer<Val> vals(n_reduced);
    compact_kernel<Col, Val>
        <<<num_round_blocks(n_reduced), BLOCK_SIZE, 0, DEFAULT_STREAM>>>(
            ranks, num_warps(n), block_cols.ptr, block_vals.ptr, n_reduced,
            cols.ptr, vals.ptr);
    CHECK_CUDA(cudaGetLastError());

    // ESC on the reduced products
    if constexpr (SortReduce) {
        return sort_reduce_compress(cols, vals, n_reduced, A.m, reduced_R.ptr,
                                    col_bits);
    } else {
        return sort_compress(cols, vals, n_reduced, A.m, reduced_R.ptr);
    }
}

template <typename Val, bool NarrowKeys, bool SortReduce>
CSRMatrixOut<Val> hash_esc_variant(const CSRMatrix<Val>& A,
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
    // A key has the bits of an offset in a thread block and of a column.
    // The columns are below B.n, and without NarrowKeys only known to be
    // an int32_t.
    const int col_bits = index_bits(NarrowKeys ? B.n : INT32_MAX);
    const int key_bits = index_bits(BLOCK_PRODUCTS) + col_bits;
    // A slot of a table holds a key + 1, which needs a type with more bits
    // than a key
    if (key_bits < 16) {
        return hash_esc<uint16_t, uint16_t, SortReduce>(A, B, T.ptr, n,
                                                        col_bits);
    }
    if (NarrowKeys && fits_uint16(B.n)) {
        return hash_esc<uint32_t, uint16_t, SortReduce>(A, B, T.ptr, n,
                                                        col_bits);
    }
    if (key_bits < 32) {
        return hash_esc<uint32_t, int32_t, SortReduce>(A, B, T.ptr, n,
                                                       col_bits);
    }
    return hash_esc<unsigned long long, int32_t, SortReduce>(A, B, T.ptr, n,
                                                             col_bits);
}

}  // namespace

template <typename Val, bool NarrowKeys>
CSRMatrixOut<Val> spgemm_hash_esc(const CSRMatrix<Val>& A,
                                  const CSRMatrix<Val>& B) {
    return hash_esc_variant<Val, NarrowKeys, false>(A, B);
}

template <typename Val>
CSRMatrixOut<Val> spgemm_hash_esc_sort_reduce(const CSRMatrix<Val>& A,
                                              const CSRMatrix<Val>& B) {
    return hash_esc_variant<Val, true, true>(A, B);
}

// The variants for float and for double
template CSRMatrixOut<float> spgemm_hash_esc<float, true>(
    const CSRMatrix<float>&, const CSRMatrix<float>&);
template CSRMatrixOut<float> spgemm_hash_esc<float, false>(
    const CSRMatrix<float>&, const CSRMatrix<float>&);
template CSRMatrixOut<double> spgemm_hash_esc<double, true>(
    const CSRMatrix<double>&, const CSRMatrix<double>&);
template CSRMatrixOut<double> spgemm_hash_esc<double, false>(
    const CSRMatrix<double>&, const CSRMatrix<double>&);
template CSRMatrixOut<float> spgemm_hash_esc_sort_reduce<float>(
    const CSRMatrix<float>&, const CSRMatrix<float>&);
template CSRMatrixOut<double> spgemm_hash_esc_sort_reduce<double>(
    const CSRMatrix<double>&, const CSRMatrix<double>&);
