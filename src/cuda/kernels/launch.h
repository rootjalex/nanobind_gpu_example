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

// A kernel over items that searches for each item runs in ROUNDS rounds.
// A warp has consecutive items, and in each round its threads take the next
// warpSize of them, one each. The items of a round come after the items of
// the round before, so a search can start where the search for the last item
// of that round ended, see find_offset in partition.h.
const int32_t ROUNDS = 8;

// Number of blocks to launch n items in ROUNDS rounds
inline uint32_t num_round_blocks(int32_t n) {
    const int32_t block_items = BLOCK_SIZE * ROUNDS;
    // Item indices are int32_t
    if (n > INT32_MAX - block_items) {
        throw std::length_error("Failed to launch kernel, too many items");
    }
    return (n + block_items - 1) / block_items;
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

// Whether an index of a dimension of size n fits in a uint16_t. A kernel
// that moves indices is a template on their type, and the host launches it
// with the narrowest type that the dimension fits.
inline bool fits_uint16(int32_t n) {
    return index_bits(n) <= 16;
}
