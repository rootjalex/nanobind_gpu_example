#include "common.h"
#include "kernels/compress.h"

namespace {

struct DenseScatter {
    float* w;

    __device__ void operator()(int32_t t, int32_t i, float v) const {
        atomicAdd(&w[i], v);
    }
};

}  // namespace

SparseVectorOut spmspv_dense(const CSCMatrix& A, const SparseVector& x) {
    Buffer<int32_t> T(x.nnz + 1);
    const int32_t n = partition(A, x, T.ptr);
    if (n == 0) {
        return {};
    }

    Buffer<float> w(A.m);
    CHECK_CUDA(cudaMemsetAsync(w.ptr, 0, A.m * sizeof(float), DEFAULT_STREAM));
    execute(A, x, T.ptr, n, DenseScatter{w.ptr});

    const Compressed z = compress(DenseSlots{w.ptr}, A.m);
    return {z.crd, z.val, z.nnz};
}
