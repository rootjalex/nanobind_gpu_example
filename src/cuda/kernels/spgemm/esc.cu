#include "esc.h"

using namespace spgemm;

namespace {

// Thread t writes its product to slot t. The products of a row of C are
// consecutive slots.
template <typename Col>
struct EscScatter {
    Col* cols;
    float* vals;

    __device__ void operator()(int32_t t, int32_t k, float v) const {
        cols[t] = k;
        vals[t] = v;
    }
};

// ESC on n products, with the columns of the products as Col
template <typename Col>
CSRMatrixOut esc(const CSRMatrix& A, const CSRMatrix& B, const int32_t* T,
                 int32_t n) {
    Buffer<int32_t> R(A.m + 1);
    row_products(A, T, R.ptr);

    // Expand
    Buffer<Col> cols(n);
    Buffer<float> vals(n);
    execute(A, B, T, n, EscScatter<Col>{cols.ptr, vals.ptr});

    return sort_compress(cols, vals, n, A.m, R.ptr);
}

}  // namespace

template <bool NarrowKeys>
CSRMatrixOut spgemm_esc(const CSRMatrix& A, const CSRMatrix& B) {
    Buffer<int32_t> T(A.nnz + 1);
    const int32_t n = partition(A, B, T.ptr);
    if (n == 0) {
        return no_products(A.m);
    }
    if (NarrowKeys && fits_uint16(B.n)) {
        return esc<uint16_t>(A, B, T.ptr, n);
    }
    return esc<int32_t>(A, B, T.ptr, n);
}

template CSRMatrixOut spgemm_esc<true>(const CSRMatrix&, const CSRMatrix&);
template CSRMatrixOut spgemm_esc<false>(const CSRMatrix&, const CSRMatrix&);
