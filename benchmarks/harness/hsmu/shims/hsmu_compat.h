// Lets unmodified HSMU-SpGEMM compile with CUDA 13, and gives it the memory
// pool of the harness. Pass this file to nvcc with -include.
#pragma once
#ifdef __CUDACC__
#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include <cuda/functional>
// inc/NHC_spgemm.h defines value_t as a macro, which breaks the Thrust
// headers that src/small/symbolic.cuh includes after it. Include them first.
#include <thrust/device_vector.h>
#include <thrust/sort.h>

// cub::Max was removed in CCCL 3
namespace cub {
using Max = ::cuda::maximum<>;
}

// HSMU-SpGEMM allocates with cudaMalloc, which is far slower than the CUDA
// memory pool that the other systems in the benchmark allocate from. Give it
// the same kind of pool.
#include "../../pool.h"

// cudaFree waits for the kernels of all streams, and HSMU-SpGEMM frees
// buffers that kernels on its streams still read. Wait as well.
inline cudaError_t hsmu_compat_free(void* ptr) {
  cudaDeviceSynchronize();
  return harness::pool_free(ptr);
}

// height rows of the pitch that cudaMallocPitch gives rows of width bytes
inline cudaError_t hsmu_compat_malloc_pitch(void** ptr, size_t* pitch,
                                            size_t width, size_t height) {
  static size_t known_width = 0, known_pitch = 0;
  if (width != known_width) {
    void* row;
    const cudaError_t error = cudaMallocPitch(&row, &known_pitch, width, 1);
    if (error != cudaSuccess) {
      return error;
    }
    cudaFree(row);
    known_width = width;
  }
  *pitch = known_pitch;
  return harness::pool_malloc(ptr, known_pitch * height);
}

#define cudaMalloc harness::pool_malloc
#define cudaMallocPitch hsmu_compat_malloc_pitch
#define cudaFree hsmu_compat_free
#endif  // __CUDACC__
