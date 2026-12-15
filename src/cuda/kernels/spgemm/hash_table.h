#pragma once

#include <cuda/functional>

#include "kernels/block_reduce.h"

// The hash table of a thread block that reduces its BLOCK_PRODUCTS products
// in shared memory.

namespace spgemm {

// A thread block that hashes has more threads than one that sorts, with
// fewer products each: the tables in shared memory limit the thread blocks
// that run at a time, so a thread block with more threads keeps more threads
// running.
const int32_t HASH_THREADS = 256;

// Slots of the table, so that it is at most 2/3 full
const int32_t TABLE_SLOTS = BLOCK_PRODUCTS + BLOCK_PRODUCTS / 2;

// Key is an unsigned integer that atomicCAS takes, with more bits than a
// key: uint16_t, uint32_t or unsigned long long. The keys and the sums are
// two arrays, so that a slot has no padding between them.
template <typename Key, typename Val>
struct Table {
    // A slot holds a key + 1, so a zeroed table is empty
    Key keys[TABLE_SLOTS];
    Val sums[TABLE_SLOTS];

    // Empties the slots of this thread. The threads of the block empty the
    // table, and the table can be added to after a barrier.
    __device__ void clear() {
        for (int32_t slot = threadIdx.x; slot < TABLE_SLOTS;
             slot += blockDim.x) {
            keys[slot] = 0;
            sums[slot] = 0;
        }
    }

    // Adds v to the sum of `key`, and returns whether the key is new
    __device__ bool add(Key key, Val v) {
        using Hash = cuda::hash<Key, cuda::hash_algorithm::xxhash_32>;
        const Key held = key + 1;
        bool is_new = false;
        // Find the slot of the key, or take the first empty one
        int32_t slot = Hash{}(key) % TABLE_SLOTS;
        while (true) {
            Key found = keys[slot];
            if (found == 0) {
                found = atomicCAS(&keys[slot], Key{0}, held);
                is_new = found == 0;
            }
            if (found == 0 || found == held) {
                break;
            }
            slot = slot + 1 == TABLE_SLOTS ? 0 : slot + 1;
        }
        atomicAdd(&sums[slot], v);
        return is_new;
    }
};

}  // namespace spgemm
