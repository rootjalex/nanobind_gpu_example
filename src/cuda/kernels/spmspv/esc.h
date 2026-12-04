#pragma once

#include <cub/device/device_reduce.cuh>
#include <cuda/std/functional>

#include "common.h"

// Thread o copies nonzero o of z
template <typename Row>
__global__ void copy_kernel(const Row* rows, const float* sums, int32_t nnz,
                            int32_t* crd, float* val) {
    const int32_t o = blockIdx.x * blockDim.x + threadIdx.x;
    if (o < nnz) {
        crd[o] = rows[o];
        val[o] = sums[o];
    }
}

// The steps of ESC after the expansion: sorts n products by row on the bits
// [0, end_bit) of the rows, and adds the products of the same row. keys and
// vals hold the rows and values of the products. keys_alt and vals_alt have
// room for n products, and all four buffers are overwritten. Row is an
// unsigned integer that the rows fit in.
template <typename Row>
SparseVectorOut sort_compress(Row* keys, Row* keys_alt, float* vals,
                              float* vals_alt, int32_t n, int end_bit) {
    // Sort
    const bool in_alt = sort_pairs(keys, keys_alt, vals, vals_alt, n, end_bit);
    const Row* sorted_keys = in_alt ? keys_alt : keys;
    const float* sorted_vals = in_alt ? vals_alt : vals;
    // The other buffers are free
    Row* unique_keys = in_alt ? keys : keys_alt;
    float* sums = in_alt ? vals : vals_alt;

    // Compress
    Buffer<int32_t> z_nnz(1);
    run_cub([&](void* temp, size_t& bytes) {
        return cub::DeviceReduce::ReduceByKey(
            temp, bytes, sorted_keys, unique_keys, sorted_vals, sums, z_nnz.ptr,
            ::cuda::std::plus<>{}, n, DEFAULT_STREAM);
    });
    const int32_t nnz = read_scalar(z_nnz.ptr);

    // Copy to buffers of the right size
    Buffer<int32_t> z_crd(nnz);
    Buffer<float> z_val(nnz);
    copy_kernel<Row><<<num_blocks(nnz), BLOCK_SIZE, 0, DEFAULT_STREAM>>>(
        unique_keys, sums, nnz, z_crd.ptr, z_val.ptr);
    CHECK_CUDA(cudaGetLastError());

    return {z_crd.release(), z_val.release(), nnz};
}
