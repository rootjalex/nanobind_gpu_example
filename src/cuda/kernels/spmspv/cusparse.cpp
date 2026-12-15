#include "kernels/pool.h"
#include "kernels/spgemm/spgemm.h"
#include "kernels/utils.h"
#include "spmspv.h"

SparseVectorOut spmspv_cusparse(const CSCMatrix& A, const SparseVector& x) {
    if (x.nnz == 0 || A.nnz == 0) {
        return {};
    }

    // cuSPARSE has no SpMSpV, so compute z^T = x^T A^T with its SpGEMM.
    // A in CSC is A^T in CSR, and x^T is a CSR matrix with one row.
    const int32_t x_pos_host[2] = {0, x.nnz};
    Buffer<int32_t> x_pos(2);
    CHECK_CUDA(cudaMemcpyAsync(x_pos.ptr, x_pos_host, sizeof(x_pos_host),
                               cudaMemcpyHostToDevice, DEFAULT_STREAM));
    const CSRMatrix<float> xT{x_pos.ptr, x.crd, x.val, 1, A.n, x.nnz};
    const CSRMatrix<float> AT{A.pos, A.crd, A.val, A.n, A.m, A.nnz};

    const CSRMatrixOut<float> zT = spgemm_cusparse(xT, AT);
    gpu_free(zT.pos);
    return {zT.crd, zT.val, zT.nnz};
}
