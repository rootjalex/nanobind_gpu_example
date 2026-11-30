#include "partition.h"

#include <cub/device/device_scan.cuh>

#include "launch.h"

namespace {

// Thread e writes the length of the segment that entry e of crd selects.
// The entry after the last one is 0.
__global__ void segment_lengths_kernel(const int32_t* pos, const int32_t* crd,
                                       int32_t count, int32_t* lengths) {
    const int32_t e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e > count) {
        return;
    }
    if (e == count) {
        lengths[e] = 0;
        return;
    }
    const int32_t segment = crd[e];
    lengths[e] = pos[segment + 1] - pos[segment];
}

}  // namespace

int32_t partition(const int32_t* pos, const int32_t* crd, int32_t count,
                  int32_t* T) {
    segment_lengths_kernel<<<num_blocks(count + 1), BLOCK_SIZE, 0,
                             DEFAULT_STREAM>>>(pos, crd, count, T);
    CHECK_CUDA(cudaGetLastError());

    // The offsets are the prefix sum of the lengths, in place
    run_cub([&](void* temp, size_t& bytes) {
        return cub::DeviceScan::ExclusiveSum(temp, bytes, T, count + 1,
                                             DEFAULT_STREAM);
    });
    return read_scalar(T + count);
}
