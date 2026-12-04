#pragma once

#include <cub/device/device_scan.cuh>
#include <cuda/std/algorithm>

#include "kernels/launch.h"

// Count, sum, emit compression of `size` slots into the coordinates and
// values of the slots that hold a nonzero. The nonzeros keep the order of
// their slots.
//
// A Slots type says which slots hold a nonzero. count only needs nonzero.
//     bool nonzero(int32_t slot)
//     int32_t crd(int32_t slot)
//     float val(int32_t slot)

// warpSize for host code. It is 32 on every NVIDIA GPU.
const int32_t WARP_SIZE = 32;

// Number of warps of `size` slots
inline int32_t num_warps(int32_t size) {
    return (size + WARP_SIZE - 1) / WARP_SIZE;
}

// crd and val have nnz entries and are allocated with gpu_alloc.
// Without nonzeros, there are no buffers.
struct Compressed {
    int32_t* crd = nullptr;
    float* val = nullptr;
    int32_t nnz = 0;
};

// Which slots hold a nonzero: the mask of each warp of slots, and the number
// of nonzeros before each warp. Both have num_warps(size) + 1 entries.
struct Ranks {
    const uint32_t* masks;
    const int32_t* offsets;

    // Number of nonzeros before slot, for slot in [0, size]
    __device__ int32_t before(int32_t slot) const {
        const int32_t warp = slot / warpSize;
        const uint32_t earlier = (1u << (slot % warpSize)) - 1;
        return offsets[warp] + cuda::std::popcount(masks[warp] & earlier);
    }
};

// Slot i of a dense vector holds row i
struct DenseSlots {
    const float* w;

    __device__ bool nonzero(int32_t slot) const { return w[slot] != 0; }
    __device__ int32_t crd(int32_t slot) const { return slot; }
    __device__ float val(int32_t slot) const { return w[slot]; }
};

// Count: each warp writes the mask and the count of its nonzeros
template <typename Slots>
__global__ void count_kernel(Slots slots, int32_t size, uint32_t* masks,
                             int32_t* counts) {
    const int32_t slot = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t mask =
        __ballot_sync(0xffffffff, slot < size && slots.nonzero(slot));
    if (slot < size && slot % warpSize == 0) {
        masks[slot / warpSize] = mask;
        counts[slot / warpSize] = cuda::std::popcount(mask);
    }
}

// Emit: thread o writes the o-th nonzero
template <typename Slots>
__global__ void emit_kernel(Slots slots, Ranks ranks, int32_t n_warps,
                            int32_t nnz, int32_t* crd, float* val) {
    const int32_t o = blockIdx.x * blockDim.x + threadIdx.x;
    if (o >= nnz) {
        return;
    }

    const int32_t warp = cuda::std::upper_bound(ranks.offsets,
                                                ranks.offsets + n_warps, o) -
                         ranks.offsets - 1;
    // Lane of the (o - offsets[warp])-th nonzero in the warp
    const int32_t lane =
        __fns(ranks.masks[warp], 0, o - ranks.offsets[warp] + 1);
    const int32_t slot = warp * warpSize + lane;
    crd[o] = slots.crd(slot);
    val[o] = slots.val(slot);
}

// Sum: turns the counts of the warps of `size` slots into offsets, in place.
// masks and offsets have num_warps(size) + 1 entries. The last offset is the
// number of nonzeros.
inline void sum_counts(uint32_t* masks, int32_t* offsets, int32_t size) {
    const int32_t n_warps = num_warps(size);
    // The entry after the last warp has no nonzeros, so its offset is the
    // total
    CHECK_CUDA(
        cudaMemsetAsync(masks + n_warps, 0, sizeof(uint32_t), DEFAULT_STREAM));
    CHECK_CUDA(cudaMemsetAsync(offsets + n_warps, 0, sizeof(int32_t),
                               DEFAULT_STREAM));
    run_cub([&](void* temp, size_t& bytes) {
        return cub::DeviceScan::ExclusiveSum(temp, bytes, offsets, n_warps + 1,
                                             DEFAULT_STREAM);
    });
}

// Count and sum. Fills masks and offsets (num_warps(size) + 1 entries each)
// for Ranks, and returns the number of nonzeros.
template <typename Slots>
int32_t count(Slots slots, int32_t size, uint32_t* masks, int32_t* offsets) {
    // Count, into offsets
    count_kernel<Slots><<<num_blocks(size), BLOCK_SIZE, 0, DEFAULT_STREAM>>>(
        slots, size, masks, offsets);
    CHECK_CUDA(cudaGetLastError());
    sum_counts(masks, offsets, size);
    return read_scalar(offsets + num_warps(size));
}

// Emit, for the ranks and the number of nonzeros that count returned
template <typename Slots>
Compressed emit(Slots slots, Ranks ranks, int32_t size, int32_t nnz) {
    if (nnz == 0) {
        return {};
    }
    Buffer<int32_t> crd(nnz);
    Buffer<float> val(nnz);
    emit_kernel<Slots><<<num_blocks(nnz), BLOCK_SIZE, 0, DEFAULT_STREAM>>>(
        slots, ranks, num_warps(size), nnz, crd.ptr, val.ptr);
    CHECK_CUDA(cudaGetLastError());
    return {crd.release(), val.release(), nnz};
}

template <typename Slots>
Compressed compress(Slots slots, int32_t size) {
    Buffer<uint32_t> masks(num_warps(size) + 1);
    Buffer<int32_t> offsets(num_warps(size) + 1);
    const int32_t nnz = count(slots, size, masks.ptr, offsets.ptr);
    return emit(slots, Ranks{masks.ptr, offsets.ptr}, size, nnz);
}
