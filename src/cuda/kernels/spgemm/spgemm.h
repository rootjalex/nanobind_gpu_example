#pragma once

#include <cstdint>

// m x n matrix in CSR
struct CSRMatrix {
    const int32_t* pos;
    const int32_t* crd;
    const float* val;
    int32_t m;
    int32_t n;
    int32_t nnz;
};

// pos (m + 1 entries), crd and val are allocated with gpu_alloc, and the
// columns of each row are sorted. A matrix without nonzeros has no crd or val.
struct CSRMatrixOut {
    int32_t* pos = nullptr;
    int32_t* crd = nullptr;
    float* val = nullptr;
    int32_t nnz = 0;
};

// C = A B, row by row (Gustavson): C(i, k) is the sum over j of
// A(i, j) B(j, k). The variants differ in how they scatter the products.

// Expand, sort the columns of each row, compress. With NarrowKeys, the
// columns of the products are 16-bit if B has few enough columns. Without,
// they are always 32-bit.
template <bool NarrowKeys>
CSRMatrixOut spgemm_esc(const CSRMatrix& A, const CSRMatrix& B);

// ESC, after each thread block sorts its products and adds the ones with
// the same row and column in shared memory. With NarrowKeys, a sort key has
// the bits needed for the columns of B and for the rows of its thread block,
// and is a 32-bit integer if the keys of any thread block fit, and the
// columns of the reduced products are as in spgemm_esc. Without, a key has
// the 31 bits of any column and the bits of any row of a thread block, and
// is a 64-bit integer. With Radix, the thread blocks sort with a radix sort
// on the bits of a key, and without, with a merge sort, which compares whole
// keys.
template <bool NarrowKeys, bool Radix>
CSRMatrixOut spgemm_block_esc(const CSRMatrix& A, const CSRMatrix& B);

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
template <SegmentSort Sort, bool OneRowRadix>
CSRMatrixOut spgemm_block_esc_segmented(const CSRMatrix& A, const CSRMatrix& B);

// ESC, after each thread block adds its products to a hash table in shared
// memory, which adds the ones with the same row and column. With NarrowKeys,
// a key of the table has the bits needed for the columns of B and for the
// rows of a thread block, and is a 16-bit or a 32-bit integer if it fits,
// and the columns of the reduced products are as in spgemm_esc. Without, a
// key has the 31 bits of any column, and is a 64-bit integer.
template <bool NarrowKeys>
CSRMatrixOut spgemm_hash_esc(const CSRMatrix& A, const CSRMatrix& B);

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
template <bool Merged, bool NarrowKeys>
CSRMatrixOut spgemm_adaptive_esc(const CSRMatrix& A, const CSRMatrix& B);

// cuSPARSE's SpGEMM, as a baseline
CSRMatrixOut spgemm_cusparse(const CSRMatrix& A, const CSRMatrix& B);
