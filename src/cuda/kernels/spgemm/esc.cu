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

    __device__ bool nonzero(int32_t t) const {
        // A new column, or the same column in the next row
        return t == 0 || cols[t] != cols[t - 1] || row_begin(R, m, t) == t;
    }
};

// Emit: thread t adds product t to its nonzero of C. Each warp first sums
// its products of the same nonzero, so a nonzero gets one add per warp that
// its products are in. val must be zero.
__global__ void emit_kernel(Ranks ranks, const uint32_t* cols,
                            const float* vals, int32_t n, int32_t* crd,
                            float* val) {
    const int32_t t = blockIdx.x * blockDim.x + threadIdx.x;
    const int32_t warp = t / warpSize;
    const int32_t lane = t % warpSize;
    // The whole warp is past the last product
    if (warp * warpSize >= n) {
        return;
    }
    // Lanes of the first product of each nonzero
    const uint32_t heads = ranks.masks[warp];

    // Sum of the products of the same nonzero in the lanes up to this one.
    // After the round with distance d, sum covers the 2 d lanes up to this
    // one.
    float sum = t < n ? vals[t] : 0;
    for (int32_t d = 1; d < warpSize; d *= 2) {
        const float before = __shfl_up_sync(0xffffffff, sum, d);
        if (lane >= d) {
            // The product d lanes before is of the same nonzero if no
            // nonzero starts after it
            const uint32_t between = ((1u << d) - 1) << (lane - d + 1);
            if ((heads & between) == 0) {
                sum += before;
            }
        }
    }

    // The last product of a nonzero in this warp has the sum
    const bool last_lane = lane == warpSize - 1;
    const bool last = t == n - 1 || last_lane || (heads >> (lane + 1) & 1);
    if (t >= n || !last) {
        return;
    }
    const int32_t o = ranks.before(t + 1) - 1;
    crd[o] = cols[t];
    // Only a nonzero with products in other warps needs an atomic add
    const bool starts_here = (heads & ((2u << lane) - 1)) != 0;
    const bool ends_here =
        t == n - 1 || !last_lane || (ranks.masks[warp + 1] & 1);
    if (starts_here && ends_here) {
        val[o] = sum;
    } else {
        atomicAdd(&val[o], sum);
    }
}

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
    const uint32_t* sorted_cols = d_cols.Current();
    Buffer<uint32_t> masks(num_warps(n) + 1);
    Buffer<int32_t> offsets(num_warps(n) + 1);
    const Ranks ranks{masks.ptr, offsets.ptr};
    const int32_t nnz =
        count(Runs{R.ptr, A.m, sorted_cols}, n, masks.ptr, offsets.ptr);
    Buffer<int32_t> C_crd(nnz);
    Buffer<float> C_val(nnz);
    CHECK_CUDA(cudaMemsetAsync(C_val.ptr, 0, nnz * sizeof(float),
                               DEFAULT_STREAM));
    emit_kernel<<<num_blocks(n), BLOCK_SIZE, 0, DEFAULT_STREAM>>>(
        ranks, sorted_cols, d_vals.Current(), n, C_crd.ptr, C_val.ptr);
    CHECK_CUDA(cudaGetLastError());

    row_offsets_kernel<<<num_blocks(A.m + 1), BLOCK_SIZE, 0, DEFAULT_STREAM>>>(
        R.ptr, ranks, A.m, C_pos.ptr);
    CHECK_CUDA(cudaGetLastError());

    return {C_pos.release(), C_crd.release(), C_val.release(), nnz};
}
