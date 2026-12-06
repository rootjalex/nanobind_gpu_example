find_package(CUDAToolkit REQUIRED)

include(FetchCCCL)

target_sources(
    nanobind_gpu_example_ext
    PRIVATE
    add.cpp
    spgemm.cpp
    spmspv.cpp
    kernels/add.cu
    kernels/add.h
    kernels/compress.h
    kernels/free.cu
    kernels/free.h
    kernels/block_reduce.h
    kernels/launch.h
    kernels/partition.cu
    kernels/partition.h
    kernels/pool.cu
    kernels/pool.h
    kernels/utils.cu
    kernels/utils.h
    kernels/spgemm/block_esc.cu
    kernels/spgemm/common.h
    kernels/spgemm/cusparse.cpp
    kernels/spgemm/esc.cu
    kernels/spgemm/esc.h
    kernels/spgemm/hash_esc.cu
    kernels/spgemm/adaptive_esc.cu
    kernels/spgemm/spgemm.h
    kernels/spmspv/block_esc.cu
    kernels/spmspv/common.h
    kernels/spmspv/cusparse.cpp
    kernels/spmspv/dense.cu
    kernels/spmspv/esc.cu
    kernels/spmspv/esc.h
    kernels/spmspv/hash.cu
    kernels/spmspv/spmspv.h
)

target_compile_definitions(
    nanobind_gpu_example_ext
    PRIVATE
    USE_CUDA
)

target_link_libraries(
    nanobind_gpu_example_ext
    PRIVATE
    CCCL::CCCL
    CUDA::cudart
    CUDA::cusparse
)

target_include_directories(
    nanobind_gpu_example_ext
    PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
)
