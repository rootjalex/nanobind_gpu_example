#pragma once

#include <climits>
#include <cstdint>
#include <cuda/std/bit>
#include <stdexcept>

#include "kernels/pool.h"
#include "kernels/utils.h"

const uint32_t BLOCK_SIZE = 256;

// Number of blocks to launch n threads
inline uint32_t num_blocks(int32_t n) {
    // Thread indices are int32_t
    if (n > INT32_MAX - static_cast<int32_t>(BLOCK_SIZE)) {
        throw std::length_error("Failed to launch kernel, too many threads");
    }
    return (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
}

// Calls a cub algorithm twice, first to get the temporary storage size
template <typename F>
void run_cub(F&& f) {
    size_t bytes = 0;
    CHECK_CUDA(f(nullptr, bytes));
    Buffer<char> temp(bytes);
    CHECK_CUDA(f(temp.ptr, bytes));
}

// Number of bits in an index of a dimension of size n
inline int index_bits(int32_t n) {
    return cuda::std::bit_width(static_cast<uint32_t>(n - 1));
}
