#include <cub/device/device_segmented_sort.cuh>

#include "common.h"
#include "kernels/compress.h"

using namespace spgemm;

namespace {

// Thread t writes its product to slot t. The products of a row of C are
// consecutive slots.
struct EscScatter {
    uint32_t* cols;
    float* vals;

    __device__ void operator()(int32_t t, int32_t k, float v) const {
        cols[t] = k;
        vals[t] = v;
    }
};

// The sorted products as slots. The first product of each column of a row
// holds a nonzero of C, which is the sum of the products of that column.
struct Runs {
    // Offset of the products of each row, m + 1 entries
    const int32_t* R;
    int32_t m;
    const uint32_t* cols;
    const float* vals;

    __device__ bool nonzero(int32_t t) const {
        // A new column, or the same column in the next row
        return t == 0 || cols[t] != cols[t - 1] || row_begin(R, m, t) == t;
    }
    __device__ int32_t crd(int32_t t) const { return cols[t]; }
    __device__ float val(int32_t t) const {
        const int32_t end = row_end(R, m, t);
        float sum = vals[t];
        for (int32_t u = t + 1; u < end && cols[u] == cols[t]; u++) {
            sum += vals[u];
        }
        return sum;
    }
};

// Thread i writes the offset of row i of C, which is the number of nonzeros
// before the first product of the row
__global__ void row_offsets_kernel(const int32_t* R, Ranks ranks, int32_t m,
                                   int32_t* pos) {
    const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i <= m) {
        pos[i] = ranks.before(R[i]);
    }
}

}  // namespace

CSRMatrixOut spgemm_esc(const CSRMatrix& A, const CSRMatrix& B) {
    Buffer<int32_t> C_pos(A.m + 1);
    Buffer<int32_t> T(A.nnz + 1);
    const int32_t n = partition(A, B, T.ptr);
    if (n == 0) {
        CHECK_CUDA(cudaMemsetAsync(C_pos.ptr, 0, (A.m + 1) * sizeof(int32_t),
                                   DEFAULT_STREAM));
        return {C_pos.release(), nullptr, nullptr, 0};
    }
    Buffer<int32_t> R(A.m + 1);
    row_products(A, T.ptr, R.ptr);

    // Expand. The sort needs a second buffer for cols and vals.
    Buffer<uint32_t> cols(n), cols_alt(n);
    Buffer<float> vals(n), vals_alt(n);
    execute(A, B, T.ptr, n, EscScatter{cols.ptr, vals.ptr});

    // Sort the columns of each row
    cub::DoubleBuffer<uint32_t> d_cols(cols.ptr, cols_alt.ptr);
    cub::DoubleBuffer<float> d_vals(vals.ptr, vals_alt.ptr);
    run_cub([&](void* temp, size_t& bytes) {
        return cub::DeviceSegmentedSort::SortPairs(
            temp, bytes, d_cols, d_vals, n, A.m, R.ptr, R.ptr + 1,
            DEFAULT_STREAM);
    });

    // Compress: add the products with the same row and column
    const Runs runs{R.ptr, A.m, d_cols.Current(), d_vals.Current()};
    Buffer<uint32_t> masks(num_warps(n) + 1);
    Buffer<int32_t> offsets(num_warps(n) + 1);
    const Ranks ranks{masks.ptr, offsets.ptr};
    const int32_t nnz = count(runs, n, masks.ptr, offsets.ptr);
    const Compressed C = emit(runs, ranks, n, nnz);
    Buffer<int32_t> C_crd(C.crd);
    Buffer<float> C_val(C.val);

    row_offsets_kernel<<<num_blocks(A.m + 1), BLOCK_SIZE, 0, DEFAULT_STREAM>>>(
        R.ptr, ranks, A.m, C_pos.ptr);
    CHECK_CUDA(cudaGetLastError());

    return {C_pos.release(), C_crd.release(), C_val.release(), nnz};
}
