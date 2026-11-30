#include <cusparse.h>

#include "kernels/pool.h"
#include "kernels/utils.h"
#include "spgemm.h"

#define CHECK_CUSPARSE(func)                                     \
    do {                                                         \
        const cusparseStatus_t check_cusparse_status_ = (func);  \
        if (check_cusparse_status_ != CUSPARSE_STATUS_SUCCESS) { \
            throw std::runtime_error(                            \
                cusparseGetErrorString(check_cusparse_status_)); \
        }                                                        \
    } while (false)

namespace {

// Destroys the cuSPARSE objects of one call
struct Descriptors {
    cusparseConstSpMatDescr_t A = nullptr;
    cusparseConstSpMatDescr_t B = nullptr;
    cusparseSpMatDescr_t C = nullptr;
    cusparseSpGEMMDescr_t spgemm = nullptr;

    ~Descriptors() {
        cusparseDestroySpMat(A);
        cusparseDestroySpMat(B);
        cusparseDestroySpMat(C);
        cusparseSpGEMM_destroyDescr(spgemm);
    }
};

cusparseConstSpMatDescr_t describe(const CSRMatrix& A) {
    cusparseConstSpMatDescr_t descriptor = nullptr;
    CHECK_CUSPARSE(cusparseCreateConstCsr(
        &descriptor, A.m, A.n, A.nnz, A.pos, A.crd, A.val, CUSPARSE_INDEX_32I,
        CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F));
    return descriptor;
}

}  // namespace

CSRMatrixOut spgemm_cusparse(const CSRMatrix& A, const CSRMatrix& B) {
    Buffer<int32_t> C_pos(A.m + 1);
    if (A.nnz == 0 || B.nnz == 0) {
        CHECK_CUDA(cudaMemsetAsync(C_pos.ptr, 0, (A.m + 1) * sizeof(int32_t),
                                   DEFAULT_STREAM));
        return {C_pos.release(), nullptr, nullptr, 0};
    }

    static cusparseHandle_t handle = nullptr;
    if (!handle) {
        CHECK_CUSPARSE(cusparseCreate(&handle));
        CHECK_CUSPARSE(cusparseSetStream(handle, DEFAULT_STREAM));
    }

    Descriptors d;
    d.A = describe(A);
    d.B = describe(B);
    CHECK_CUSPARSE(cusparseCreateCsr(
        &d.C, A.m, B.n, 0, C_pos.ptr, nullptr, nullptr, CUSPARSE_INDEX_32I,
        CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F));
    CHECK_CUSPARSE(cusparseSpGEMM_createDescr(&d.spgemm));

    const float alpha = 1.0f;
    const float beta = 0.0f;
    const cusparseOperation_t op = CUSPARSE_OPERATION_NON_TRANSPOSE;
    const cusparseSpGEMMAlg_t alg = CUSPARSE_SPGEMM_DEFAULT;

    size_t size1 = 0;
    CHECK_CUSPARSE(cusparseSpGEMM_workEstimation(
        handle, op, op, &alpha, d.A, d.B, &beta, d.C, CUDA_R_32F, alg,
        d.spgemm, &size1, nullptr));
    Buffer<char> buffer1(size1);
    CHECK_CUSPARSE(cusparseSpGEMM_workEstimation(
        handle, op, op, &alpha, d.A, d.B, &beta, d.C, CUDA_R_32F, alg,
        d.spgemm, &size1, buffer1.ptr));

    size_t size2 = 0;
    CHECK_CUSPARSE(cusparseSpGEMM_compute(handle, op, op, &alpha, d.A, d.B,
                                          &beta, d.C, CUDA_R_32F, alg,
                                          d.spgemm, &size2, nullptr));
    Buffer<char> buffer2(size2);
    CHECK_CUSPARSE(cusparseSpGEMM_compute(handle, op, op, &alpha, d.A, d.B,
                                          &beta, d.C, CUDA_R_32F, alg,
                                          d.spgemm, &size2, buffer2.ptr));

    int64_t rows, cols, nnz;
    CHECK_CUSPARSE(cusparseSpMatGetSize(d.C, &rows, &cols, &nnz));
    if (nnz == 0) {
        // cuSPARSE has not written C_pos
        CHECK_CUDA(cudaMemsetAsync(C_pos.ptr, 0, (A.m + 1) * sizeof(int32_t),
                                   DEFAULT_STREAM));
        return {C_pos.release(), nullptr, nullptr, 0};
    }
    Buffer<int32_t> C_crd(nnz);
    Buffer<float> C_val(nnz);
    CHECK_CUSPARSE(
        cusparseCsrSetPointers(d.C, C_pos.ptr, C_crd.ptr, C_val.ptr));
    CHECK_CUSPARSE(cusparseSpGEMM_copy(handle, op, op, &alpha, d.A, d.B, &beta,
                                       d.C, CUDA_R_32F, alg, d.spgemm));

    return {C_pos.release(), C_crd.release(), C_val.release(),
            static_cast<int32_t>(nnz)};
}
