# Builds the SpMSpV benchmark executable of every system:
#
#   cmake -S benchmarks/harness -B build/harness
#   cmake --build build/harness -j
#
# The executables are build/harness/ours_spmspv, grb_spmspv and lay_spmspv.
# The other systems are submodules in third_party, and are built unmodified.
cmake_minimum_required(VERSION 4.0)
project(spmspv_harness LANGUAGES CXX CUDA)

if (NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif ()
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
# Build for the GPU of this machine
set(CMAKE_CUDA_ARCHITECTURES native)

set(REPO ${CMAKE_CURRENT_SOURCE_DIR}/../..)
set(THIRD_PARTY ${REPO}/third_party)
if (NOT EXISTS ${THIRD_PARTY}/graphblast/ext/moderngpu/include)
    message(FATAL_ERROR
        "The submodules are missing, run: git submodule update --init --recursive")
endif ()

find_package(CUDAToolkit REQUIRED)
list(APPEND CMAKE_MODULE_PATH ${REPO}/cmake)
include(FetchCCCL)

# ------------------------------------------------------------------------------
# Ours
# ------------------------------------------------------------------------------
set(KERNELS ${REPO}/src/cuda/kernels)
add_executable(
    ours_spmspv
    ours/ours_spmspv.cu
    ${KERNELS}/pool.cu
    ${KERNELS}/utils.cu
    ${KERNELS}/spmspv/cusparse.cpp
    ${KERNELS}/spmspv/dense.cu
    ${KERNELS}/spmspv/esc.cu
    ${KERNELS}/spmspv/hash.cu
    ${KERNELS}/spmspv/partition.cu
)
target_include_directories(ours_spmspv PRIVATE ${REPO}/src/cuda)
target_link_libraries(ours_spmspv PRIVATE CCCL::CCCL CUDA::cudart CUDA::cusparse)

# ------------------------------------------------------------------------------
# GraphBLAST
# ------------------------------------------------------------------------------
# GraphBLAST needs Boost.Program_options
set(BOOST_INCLUDE_LIBRARIES program_options)
FetchContent_Declare(
    Boost
    URL https://github.com/boostorg/boost/releases/download/boost-1.86.0/boost-1.86.0-cmake.tar.xz
    URL_HASH SHA256=2c5ec5edcdff47ff55e27ed9560b0a0b94b07bd07ed9928b476150e16b0efc57
    EXCLUDE_FROM_ALL
)
FetchContent_MakeAvailable(Boost)

set(GRAPHBLAST ${THIRD_PARTY}/graphblast)
add_executable(
    grb_spmspv
    graphblast/grb_spmspv.cu
    ${GRAPHBLAST}/ext/moderngpu/src/mgpucontext.cu
    ${GRAPHBLAST}/ext/moderngpu/src/mgpuutil.cpp
)
# graphblast/shims comes first, its cub.cuh replaces GraphBLAST's copy of CUB
# with the CUB of the CUDA toolkit
target_include_directories(
    grb_spmspv
    PRIVATE
    graphblast/shims
    ${GRAPHBLAST}/ext/moderngpu/include
    ${GRAPHBLAST}
)
# The warnings are from GraphBLAST and ModernGPU
target_compile_options(
    grb_spmspv
    PRIVATE
    -w
    $<$<COMPILE_LANGUAGE:CUDA>:-use_fast_math>
    $<$<COMPILE_LANGUAGE:CUDA>:SHELL:-include ${CMAKE_CURRENT_SOURCE_DIR}/graphblast/shims/grb_compat.h>
)
target_link_libraries(
    grb_spmspv
    PRIVATE
    Boost::program_options
    CUDA::cudart
    CUDA::cublas
    CUDA::cusparse
    CUDA::curand
)

# ------------------------------------------------------------------------------
# Li et al. (spmspv-adaptive)
# ------------------------------------------------------------------------------
add_executable(lay_spmspv lay/lay_spmspv.cu)
target_include_directories(
    lay_spmspv
    PRIVATE
    lay/shims
    ${THIRD_PARTY}/spmspv-adaptive/hice-spmspv/hice/la/include
    # The ModernGPU commit that the CMake files of spmspv-adaptive fetch
    ${THIRD_PARTY}/moderngpu/include
)
target_compile_definitions(lay_spmspv PRIVATE VALUE_TYPE=float)
# -fpermissive: utils_kernel.h shifts a negative constant in an enum.
# The warnings are from spmspv-adaptive and ModernGPU.
target_compile_options(
    lay_spmspv
    PRIVATE
    -w
    -Xcompiler=-fpermissive
    "SHELL:-include ${CMAKE_CURRENT_SOURCE_DIR}/lay/shims/lay_compat.h"
    "SHELL:-include ${CMAKE_CURRENT_SOURCE_DIR}/lay/shims/lay_malloc_fix.h"
)
target_link_libraries(lay_spmspv PRIVATE CUDA::cudart CUDA::cusparse)
