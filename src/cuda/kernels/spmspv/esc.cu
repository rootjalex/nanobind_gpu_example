#include "esc.h"

namespace {

// Thread t writes its product to slot t
template <typename Row>
struct EscScatter {
    Row* keys;
    float* vals;

    __device__ void operator()(int32_t t, int32_t i, float v) const {
        keys[t] = i;
        vals[t] = v;
    }
};

// ESC on n products, with the rows of the products as Row, sorted on
// their bits [0, end_bit)
template <typename Row>
SparseVectorOut esc(const CSCMatrix& A, const SparseVector& x, const int32_t* T,
                    int32_t n, int end_bit) {
    // Expand. The radix sort needs a second buffer for keys and vals.
    Buffer<Row> keys(n), keys_alt(n);
    Buffer<float> vals(n), vals_alt(n);
    execute(A, x, T, n, EscScatter<Row>{keys.ptr, vals.ptr});

    return sort_compress(keys.ptr, keys_alt.ptr, vals.ptr, vals_alt.ptr, n,
                         end_bit);
}

}  // namespace

SparseVectorOut spmspv_esc(const CSCMatrix& A, const SparseVector& x,
                           bool min_bits) {
    Buffer<int32_t> T(x.nnz + 1);
    const int32_t n = partition(A, x, T.ptr);
    if (n == 0) {
        return {};
    }
    if (!min_bits) {
        return esc<uint32_t>(A, x, T.ptr, n, 32);
    }
    if (fits_uint16(A.m)) {
        return esc<uint16_t>(A, x, T.ptr, n, index_bits(A.m));
    }
    return esc<uint32_t>(A, x, T.ptr, n, index_bits(A.m));
}
