// Gives unmodified spECK the memory pool of the benchmark. Pass this file to
// the compiler with -include.
//
// spECK allocates with cudaMalloc, which is far slower than the CUDA memory
// pool that the other systems in the benchmark allocate from. Give it the
// same kind of pool.
#pragma once
#include <cuda_runtime.h>

#ifdef __CUDACC__
// Before the defines below, which are not meant for CUB and Thrust
#include <cub/cub.cuh>
#include <thrust/device_ptr.h>
#include <thrust/device_vector.h>
#include <thrust/extrema.h>
#include <thrust/scan.h>
#endif  // __CUDACC__

#include "../../pool.h"
#define cudaMalloc harness::pool_malloc
#define cudaFree harness::pool_free
