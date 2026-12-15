#pragma once

#include <cstdint>

// m x n matrix in CSR. The values are of type Val, float or double.
template <typename Val>
struct CSRMatrix {
    const int32_t* pos;
    const int32_t* crd;
    const Val* val;
    int32_t m;
    int32_t n;
    int32_t nnz;
};

// pos (m + 1 entries), crd and val are allocated with gpu_alloc, and the
// columns of each row are sorted. A matrix without nonzeros has no crd or val.
template <typename Val>
struct CSRMatrixOut {
    int32_t* pos = nullptr;
    int32_t* crd = nullptr;
    Val* val = nullptr;
    int32_t nnz = 0;
};

// C = A B, row by row (Gustavson): C(i, k) is the sum over j of
// A(i, j) B(j, k). The variants differ in how they scatter the products.
// Each is defined for the values float and double.

// Expand, sort the columns of each row, compress. With NarrowKeys, the
// columns of the products are 16-bit if B has few enough columns. Without,
// they are always 32-bit.
template <typename Val, bool NarrowKeys>
CSRMatrixOut<Val> spgemm_esc(const CSRMatrix<Val>& A, const CSRMatrix<Val>& B);

// ESC with one sort of all products by row and column, as for COO, instead
// of a sort of the columns of each row. Every product has its row: a sort
// key has the bits needed for the rows of A and for the columns of B, and
// is a 32-bit integer if that fits.
template <typename Val>
CSRMatrixOut<Val> spgemm_esc_one_sort(const CSRMatrix<Val>& A,
                                      const CSRMatrix<Val>& B);

// spgemm_esc with NarrowKeys, in which the sort and the compression are one
// step for the rows with few enough products: a thread block sorts whole
// rows in shared memory and adds the products with the same column
template <typename Val>
CSRMatrixOut<Val> spgemm_esc_sort_reduce(const CSRMatrix<Val>& A,
                                         const CSRMatrix<Val>& B);

// ESC, after each thread block sorts its products and adds the ones with
// the same row and column in shared memory. With NarrowKeys, a sort key has
// the bits needed for the columns of B and for the rows of its thread block,
// and is a 32-bit integer if the keys of any thread block fit, and the
// columns of the reduced products are as in spgemm_esc. Without, a key has
// the 31 bits of any column and the bits of any row of a thread block, and
// is a 64-bit integer. With Radix, the thread blocks sort with a radix sort
// on the bits of a key, and without, with a merge sort, which compares whole
// keys.
template <typename Val, bool NarrowKeys, bool Radix>
CSRMatrixOut<Val> spgemm_block_esc(const CSRMatrix<Val>& A,
                                   const CSRMatrix<Val>& B);

// spgemm_block_esc with NarrowKeys and Radix, in which the reduced products
// of a row with products in several thread blocks are merged: each thread
// block leaves them sorted by column. spgemm_block_esc sorts them again.
template <typename Val>
CSRMatrixOut<Val> spgemm_block_esc_merge_runs(const CSRMatrix<Val>& A,
                                              const CSRMatrix<Val>& B);

// The sorts of the segments of spgemm_block_esc_segmented: the radix sorts
// are on the bits needed for the columns of B, and differ in how a pass
// finds where a product goes
enum class SegmentSort {
    // Two scans of the thread block per pass
    Radix,
    // One scan of both directions per pass
    RadixFused,
    // One scan per pass, and a lookup of the counts of the segment
    RadixLookup,
    Merge,
};

// Block-ESC with a sort of the thread blocks that has no rows in its keys:
// the products of a row are a segment of the products of a thread block, and
// each segment is sorted by column, with Sort. The columns are as in
// spgemm_esc with NarrowKeys. With OneRowRadix, a thread block with the
// products of one row sorts with the radix sort of spgemm_block_esc.
template <typename Val, SegmentSort Sort, bool OneRowRadix>
CSRMatrixOut<Val> spgemm_block_esc_segmented(const CSRMatrix<Val>& A,
                                             const CSRMatrix<Val>& B);

// ESC, after each thread block adds its products to a hash table in shared
// memory, which adds the ones with the same row and column. With NarrowKeys,
// a key of the table has the bits needed for the columns of B and for the
// rows of a thread block, and is a 16-bit or a 32-bit integer if it fits,
// and the columns of the reduced products are as in spgemm_esc. Without, a
// key has the 31 bits of any column, and is a 64-bit integer.
template <typename Val, bool NarrowKeys>
CSRMatrixOut<Val> spgemm_hash_esc(const CSRMatrix<Val>& A,
                                  const CSRMatrix<Val>& B);

// spgemm_hash_esc with NarrowKeys, in which the sort and the compression of
// the reduced products are one step, as in spgemm_esc_sort_reduce
template <typename Val>
CSRMatrixOut<Val> spgemm_hash_esc_sort_reduce(const CSRMatrix<Val>& A,
                                              const CSRMatrix<Val>& B);

// Block-ESC in which a thread block sorts its products, as in
// spgemm_block_esc with a radix sort, or adds them to a hash table, as in
// spgemm_hash_esc. A thread block sorts if a row has all its products in the
// block, because the sort leaves the reduced products of that row as
// nonzeros of C. The reduced products of the other thread blocks all go
// through ESC, which sorts them, and such a block hashes. It has at most
// two rows, so a key of its table has one bit for the row.
//
// A kernel decides for every thread block. With Merged, one kernel then has
// both kinds of thread block. Without, the thread blocks that hash and the
// ones that sort are two kernels, with the threads per block that suit each
// kind. NarrowKeys is as in spgemm_block_esc and spgemm_hash_esc.
template <typename Val, bool Merged, bool NarrowKeys>
CSRMatrixOut<Val> spgemm_adaptive_esc(const CSRMatrix<Val>& A,
                                      const CSRMatrix<Val>& B);

// cuSPARSE's SpGEMM, as a baseline
template <typename Val>
CSRMatrixOut<Val> spgemm_cusparse(const CSRMatrix<Val>& A,
                                  const CSRMatrix<Val>& B);
