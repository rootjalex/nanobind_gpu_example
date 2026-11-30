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

// Expand, sort the columns of each row, compress
CSRMatrixOut spgemm_esc(const CSRMatrix& A, const CSRMatrix& B);

// cuSPARSE's SpGEMM, as a baseline
CSRMatrixOut spgemm_cusparse(const CSRMatrix& A, const CSRMatrix& B);
