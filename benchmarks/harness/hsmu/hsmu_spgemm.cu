// Times HSMU-SpGEMM (third_party/hsmu, NHC in its code) on inputs written by
// benchmarks/spgemm.py, see ../spgemm.h.
//
//   hsmu_spgemm <dir> [--untimed-conversion]
//
// HSMU-SpGEMM computes in double precision, f64. Its value type is a define
// in inc/NHC_spgemm.h.
//
// Its entry point NHC_spgemm() times its stages itself, prints, and appends
// to CSV files in directories of the authors, which crashes without them.
// The harness calls the stages instead, in the order and with the
// synchronization of small_scale_NHC_spgemm() and compressed_NHC_spgemm(),
// and frees what NHC_spgemm() and the main of src/test.cu free.
//
// Every multiplication first converts B to a mask format, and in that stage
// also counts the products of every row of C. The time of a call covers the
// conversion, allocating C, computing it, having nnz(C) on the host, and
// freeing C and the temporaries.
//
// HSMU-SpGEMM's own time of a multiplication does not cover the conversion.
// With --untimed-conversion the time of a call does not cover it either.
// Every call still converts B.

#include "../spgemm.h"
#include "NHC_spgemm.cuh"

// Adds up the time of the timed parts of a call
struct Stopwatch {
    double ms = 0, t0 = 0;
    void start() { t0 = harness::now_ms(); }
    void stop() { ms += harness::now_ms() - t0; }
};

static NHC_CSR to_hsmu(harness::CSR<value_t>& A) {
    NHC_CSR matrix = {};
    matrix.M = A.m;
    matrix.N = A.n;
    matrix.nnz = A.nnz;
    matrix.rowPtr = A.pos.data();
    matrix.col = A.crd.data();
    matrix.val = A.val.data();
    HtD_value_col_ptr(&matrix);
    return matrix;
}

static void to_host(const NHC_CSR& C, harness::CSRResult<value_t>* result) {
    if (result) {
        result->pos = harness::to_host(C.d_ptr, C.M + 1);
        result->crd = harness::to_host(C.d_col, C.nnz);
        result->val = harness::to_host(C.d_val, C.nnz);
    }
}

// The stages of small_scale_NHC_spgemm(). Returns the ms of the timed ones,
// and C if result is not null.
static double multiply_small(NHC_CSR* A, NHC_CSR* B, bool time_conversion,
                             harness::CSRResult<value_t>* result) {
    NHC_CSR C = {};
    C.M = A->M;
    C.N = B->N;
    NHC_mask_matrix mask;
    NHC_bin bin;
    Stopwatch timed;

    // The conversion of B
    if (time_conversion) {
        timed.start();
    }
    matrixB_partion_for_mask(B->rowPtr, &bin, B->M);
    Initialize_mask_matrix(&mask, B, &bin);
    cudaDeviceSynchronize();
    if (time_conversion) {
        timed.stop();
    }

    timed.start();
    Form_Cptr(A, &mask, &C, bin.d_max_nnz_in_onerow);
    cudaDeviceSynchronize();
    C.rowPtr = new index_t[A->M + 1]();
    cudaMemcpy(C.rowPtr, C.d_ptr, (A->M + 1) * sizeof(index_t),
               cudaMemcpyDeviceToHost);
    C.nnz = C.rowPtr[A->M];
    cudaMalloc((void**)&C.d_col, C.nnz * sizeof(int));
    cudaMalloc((void**)&C.d_val, C.nnz * sizeof(value_t));
    Form_Ccol(&C, &mask, A, &bin);
    cudaDeviceSynchronize();
    matrix_partion_for_numeric_compute(C.rowPtr, &bin, A->M);
    cudaDeviceSynchronize();
    numeric_compute(&bin, A, B, &C);
    cudaDeviceSynchronize();
    timed.stop();

    to_host(C, result);

    timed.start();
    free_C_matrix(&C);
    // Not free_mask_matrix(): Form_Cptr() has freed the mask of B, and
    // d_nums_over_limit_hashtable was never allocated
    cudaFree(mask.after_or_mask_matrix);
    free_bin(&bin);
    timed.stop();
    return timed.ms;
}

// The stages of compressed_NHC_spgemm(). Returns the ms of the timed ones,
// and C if result is not null.
static double multiply_compressed(NHC_CSR* A, NHC_CSR* B, bool time_conversion,
                                  harness::CSRResult<value_t>* result) {
    NHC_CSR C = {};
    compressed_bin bins;
    NHC_bin bin;
    Stopwatch timed;

    timed.start();
    setup(A, B, &C, &bins);
    timed.stop();

    // The conversion takes the maximum of the last entry of C.d_ptr and the
    // products of every row, and setup() leaves that entry uninitialized.
    // Memory from the pool is not zero. Never timed.
    cudaMemset(C.d_ptr + C.M, 0, sizeof(index_t));

    // The conversion of B
    if (time_conversion) {
        timed.start();
    }
    Initialize_compressed_mask64_matrix(A, B, &C, &bin);
    if (time_conversion) {
        timed.stop();
    }

    timed.start();
    compressed_Form_tileCptr(&bins, A, B, &C);
    cudaDeviceSynchronize();
    h_compress_tileOR_for_Cptr(&bins, A, B, &C);
    cudaDeviceSynchronize();
    cudaMalloc((void**)&C.d_col, C.nnz * sizeof(int));
    cudaMalloc((void**)&C.d_val, C.nnz * sizeof(value_t));
    h_get_Ccol_from_Ctile(&bins, &C);
    cudaDeviceSynchronize();
    typedef HashMapNoValue<1> GlobalMapRowOffsets;
    h_form_cval_with_dense_accumulator<GlobalMapRowOffsets>(&bins, A, B, &C,
                                                            nullptr, 0);
    cudaDeviceSynchronize();
    timed.stop();

    to_host(C, result);

    timed.start();
    realse_NHC_tile(B);
    realse_NHC_tile(&C);
    free_C_matrix(&C);
    // HSMU-SpGEMM never frees this one
    cudaFree(C.d_tem_ptr);
    realse_compressed_bin(&bins);
    free_bin(&bin);
    timed.stop();
    return timed.ms;
}

int main(int argc, char** argv) {
    const bool untimed_conversion =
        argc == 3 && strcmp(argv[2], "--untimed-conversion") == 0;
    if (argc != 2 && !untimed_conversion) {
        fprintf(stderr, "Usage: %s <dir> [--untimed-conversion]\n", argv[0]);
        return 1;
    }
    const bool time_conversion = !untimed_conversion;
    const std::string dir = argv[1];
    auto host_A = harness::read_csr<value_t>(dir + "/A.bin");
    auto host_B = harness::read_csr<value_t>(dir + "/B.bin");
    NHC_CSR A = to_hsmu(host_A);
    NHC_CSR B = to_hsmu(host_B);

    // As NHC_spgemm() chooses
    auto multiply = [&](harness::CSRResult<value_t>* result) {
        return B.N < threshold_value_selected
                   ? multiply_small(&A, &B, time_conversion, result)
                   : multiply_compressed(&A, &B, time_conversion, result);
    };

    // As harness::time_median(), with the times that multiply() returns
    int status = 0;
    std::vector<double> times;
    for (int i = 0; i < 1 + harness::RUNS; i++) {
        const double ms = multiply(nullptr);
        if (cudaGetLastError() != cudaSuccess) {
            status = 1;
        }
        // The first call is the warmup
        if (i > 0) {
            times.push_back(ms);
        }
    }
    std::sort(times.begin(), times.end());
    harness::timed();

    harness::CSRResult<value_t> C;
    multiply(&C);
    C.status = status;
    harness::write_result(dir, C, times[times.size() / 2]);
    return 0;
}
