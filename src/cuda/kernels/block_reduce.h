#pragma once

#include <cub/block/block_discontinuity.cuh>
#include <cub/block/block_merge_sort.cuh>
#include <cub/block/block_radix_sort.cuh>
#include <cub/block/block_scan.cuh>
#include <cuda/std/functional>

#include "kernels/launch.h"

// A kernel that reduces in thread blocks: a thread block computes
// BLOCK_PRODUCTS consecutive products and adds the products with the same
// key in shared memory, after a sort by the key or in a hash table. These
// are the parts that such kernels share.

// Threads of a thread block of a kernel that sorts. Each has ROUNDS products.
const int32_t REDUCE_THREADS = 128;
const int32_t BLOCK_PRODUCTS = REDUCE_THREADS * ROUNDS;

// Number of thread blocks for n products
__host__ __device__ inline int32_t num_product_blocks(int32_t n) {
    return (n + BLOCK_PRODUCTS - 1) / BLOCK_PRODUCTS;
}

// A run is the products of a thread block with the same key. This is the
// number of runs that start in a range of products, and the sum of the last
// run in the range.
template <typename Val>
struct RunScan {
    int32_t count;
    Val sum;
};

// The runs of the range a followed by the range b
struct AddRuns {
    template <typename Val>
    __device__ RunScan<Val> operator()(const RunScan<Val>& a,
                                       const RunScan<Val>& b) const {
        return {a.count + b.count, b.count > 0 ? b.sum : a.sum + b.sum};
    }
};

// The sorts of the products of a thread block by their keys, which have
// key_bits bits and values of type ValT. A thread has ROUNDS products, and
// ROUNDS consecutive products of the sorted order afterwards.

// A merge sort, which compares the keys
template <typename KeyT, typename ValT>
struct MergeSort {
    using Key = KeyT;
    using Val = ValT;
    using Cub = cub::BlockMergeSort<Key, REDUCE_THREADS, ROUNDS, Val>;
    using TempStorage = typename Cub::TempStorage;

    __device__ static void sort(TempStorage& temp, Key (&keys)[ROUNDS],
                                Val (&values)[ROUNDS], int key_bits) {
        Cub(temp).Sort(keys, values, cuda::std::less<>{});
    }
};

// A radix sort, with one pass per 4 bits of a key
template <typename KeyT, typename ValT>
struct RadixSort {
    using Key = KeyT;
    using Val = ValT;
    using Cub = cub::BlockRadixSort<Key, REDUCE_THREADS, ROUNDS, Val>;
    using TempStorage = typename Cub::TempStorage;

    __device__ static void sort(TempStorage& temp, Key (&keys)[ROUNDS],
                                Val (&values)[ROUNDS], int key_bits) {
        Cub(temp).Sort(keys, values, 0, key_bits);
    }
};
