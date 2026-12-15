# Builds the benchmark executables of every system:
#
#   cmake -S benchmarks/harness -B build/harness
#   cmake --build build/harness -j
#
# SpMSpV: build/harness/ours_spmspv, grb_spmspv and lay_spmspv.
# SpGEMM: build/harness/ours_spgemm, nacho_spgemm, ocean_spgemm, speck_spgemm,
# hsmu_spgemm and acspgemm_spgemm.
# The other systems are submodules in third_party, and are built unmodified.
cmake_minimum_required(VERSION 4.0)
project(harness LANGUAGES CXX CUDA)

if (NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif ()
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
# Build for the GPU of this machine
set(CMAKE_CUDA_ARCHITECTURES native)

set(REPO ${CMAKE_CURRENT_SOURCE_DIR}/../..)
set(THIRD_PARTY ${REPO}/third_party)
if (NOT EXISTS ${THIRD_PARTY}/graphblast/ext/moderngpu/include
    OR NOT EXISTS ${THIRD_PARTY}/nacho/runtime
    OR NOT EXISTS ${THIRD_PARTY}/ocean/kernels
    OR NOT EXISTS ${THIRD_PARTY}/speck/include
    OR NOT EXISTS ${THIRD_PARTY}/hsmu/src
    OR NOT EXISTS ${THIRD_PARTY}/acspgemm/include)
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
    ${KERNELS}/partition.cu
    ${KERNELS}/pool.cu
    ${KERNELS}/utils.cu
    ${KERNELS}/spgemm/cusparse.cpp
    ${KERNELS}/spmspv/block_esc.cu
    ${KERNELS}/spmspv/cusparse.cpp
    ${KERNELS}/spmspv/dense.cu
    ${KERNELS}/spmspv/esc.cu
    ${KERNELS}/spmspv/hash.cu
)
target_include_directories(ours_spmspv PRIVATE ${REPO}/src/cuda)
target_link_libraries(ours_spmspv PRIVATE CCCL::CCCL CUDA::cudart CUDA::cusparse)

add_executable(
    ours_spgemm
    ours/ours_spgemm.cu
    ${KERNELS}/partition.cu
    ${KERNELS}/pool.cu
    ${KERNELS}/utils.cu
    ${KERNELS}/spgemm/block_esc.cu
    ${KERNELS}/spgemm/cusparse.cpp
    ${KERNELS}/spgemm/esc.cu
    ${KERNELS}/spgemm/hash_esc.cu
    ${KERNELS}/spgemm/adaptive_esc.cu
)
target_include_directories(ours_spgemm PRIVATE ${REPO}/src/cuda)
target_link_libraries(ours_spgemm PRIVATE CCCL::CCCL CUDA::cudart CUDA::cusparse)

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

# ------------------------------------------------------------------------------
# Nacho
# ------------------------------------------------------------------------------
# Builds the Nacho compiler from the submodule, and generates its SpGEMM
set(nacho_SKIP_INSTALL_RULES ON)
add_subdirectory(${THIRD_PARTY}/nacho nacho EXCLUDE_FROM_ALL)
set(NACHO_GENERATED ${CMAKE_CURRENT_BINARY_DIR}/nacho_generated)
add_custom_command(
    OUTPUT ${NACHO_GENERATED}/spgemm_gpu.cu ${NACHO_GENERATED}/spgemm_gpu.h
    COMMAND nacho_compiler --kernels spgemm --output-dir ${NACHO_GENERATED}
    DEPENDS nacho_compiler
    COMMENT "Generating SpGEMM with the Nacho compiler"
)

add_executable(nacho_spgemm nacho/nacho_spgemm.cu ${NACHO_GENERATED}/spgemm_gpu.cu)
target_include_directories(
    nacho_spgemm
    PRIVATE
    ${NACHO_GENERATED}
    ${THIRD_PARTY}/nacho/runtime
)
# The generated code has device lambdas
target_compile_options(nacho_spgemm PRIVATE -w --extended-lambda)
target_link_libraries(nacho_spgemm PRIVATE CCCL::CCCL CUDA::cudart)

# ------------------------------------------------------------------------------
# CUDA 12.9, for Ocean, spECK and AC-SpGEMM
# ------------------------------------------------------------------------------
# The build files of Ocean, spECK and AC-SpGEMM compile to PTX for
# compute_61, and Ocean's says not to change that. CUDA 13 no longer has
# compute_61. The three are built with the compiler, runtime and CCCL of
# CUDA 12.9, which are downloaded to third_party/cuda-12.9 and used for
# nothing else.
set(CUDA12 ${THIRD_PARTY}/cuda-12.9)
function (fetch_cuda12 component version sha256)
    set(name ${component}-linux-x86_64-${version}-archive)
    set(${component} ${CUDA12}/${name} PARENT_SCOPE)
    if (EXISTS ${CUDA12}/${name})
        return()
    endif ()
    message(STATUS "Downloading ${name}")
    file(
        DOWNLOAD
        https://developer.download.nvidia.com/compute/cuda/redist/${component}/linux-x86_64/${name}.tar.xz
        ${CUDA12}/${name}.tar.xz
        EXPECTED_HASH SHA256=${sha256}
    )
    file(ARCHIVE_EXTRACT INPUT ${CUDA12}/${name}.tar.xz DESTINATION ${CUDA12})
    file(REMOVE ${CUDA12}/${name}.tar.xz)
endfunction ()
fetch_cuda12(
    cuda_nvcc 12.9.86
    7a1a5b652e5ef85c82b721d10672fc9a2dbaab44e9bd3c65a69517bf53998c35
)
fetch_cuda12(
    cuda_cudart 12.9.79
    1f6ad42d4f530b24bfa35894ccf6b7209d2354f59101fd62ec4a6192a184ce99
)
fetch_cuda12(
    cuda_cccl 12.9.27
    8b1a5095669e94f2f9afd7715533314d418179e9452be61e2fde4c82a3e542aa
)

# The GPU that the systems built with CUDA 12.9 are compiled for. The default
# is for an RTX 5090.
set(CUDA12_GPU sm_120 CACHE STRING "GPU architecture of the CUDA 12.9 builds")

# Builds build/harness/<name> from SOURCES with the nvcc of CUDA 12.9, PTX
# for compute_61, -O3 and FLAGS. The target is <name> without _spgemm.
# -w: the warnings are from the systems.
function (add_cuda12_executable name)
    cmake_parse_arguments(ARG "" "" "FLAGS;INCLUDES;SOURCES;DEPENDS" ${ARGN})
    list(TRANSFORM ARG_INCLUDES PREPEND -I)
    add_custom_command(
        OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/${name}
        COMMAND
            ${cuda_nvcc}/bin/nvcc
            -O3 -gencode=arch=compute_61,code=${CUDA12_GPU}
            -w -Wno-deprecated-gpu-targets
            ${ARG_FLAGS}
            ${ARG_INCLUDES}
            -I${cuda_cudart}/include -I${cuda_cccl}/include
            -L${cuda_cudart}/lib
            -o ${CMAKE_CURRENT_BINARY_DIR}/${name}
            ${ARG_SOURCES}
        DEPENDS ${ARG_SOURCES} ${ARG_DEPENDS} harness.h spgemm.h pool.h
        COMMENT "Building ${name} with CUDA 12.9"
        VERBATIM
    )
    string(REPLACE _spgemm "" target ${name})
    add_custom_target(${target} ALL DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/${name})
endfunction ()

# ------------------------------------------------------------------------------
# Ocean
# ------------------------------------------------------------------------------
# Ocean is set up for a GPU by two defines in its include/Common.h, see its
# readme: the number of SMs, and 128, 96 or 80 for the KB of shared memory
# per SM. The defaults are for an RTX 5090. The build sets the defines in a
# copy of Ocean's headers, which comes first on the include path.
set(OCEAN_NUM_SM 170 CACHE STRING "NUM_SM of Ocean")
set(OCEAN_SHARED_MEMORY_KB 96 CACHE STRING "SHARED_MEMORY_KB of Ocean")

set(OCEAN ${THIRD_PARTY}/ocean)
set(OCEAN_CONFIGURED ${CMAKE_CURRENT_BINARY_DIR}/ocean_configured)
file(COPY ${OCEAN}/include/ DESTINATION ${OCEAN_CONFIGURED})
file(READ ${OCEAN}/include/Common.h OCEAN_COMMON)
foreach (define NUM_SM SHARED_MEMORY_KB)
    if (NOT OCEAN_COMMON MATCHES "#define ${define} [0-9]+")
        message(FATAL_ERROR "Failed to set ${define} in Ocean's Common.h")
    endif ()
    string(
        REGEX REPLACE
        "#define ${define} [0-9]+"
        "#define ${define} ${OCEAN_${define}}"
        OCEAN_COMMON
        "${OCEAN_COMMON}"
    )
endforeach ()
file(WRITE ${OCEAN_CONFIGURED}/Common.h "${OCEAN_COMMON}")

# The flags of Ocean's Makefile
file(GLOB OCEAN_HEADERS ${OCEAN}/include/* ${OCEAN}/kernels/*)
add_cuda12_executable(
    ocean_spgemm
    FLAGS
        -std=c++14 -D_FORCE_INLINES --expt-extended-lambda -use_fast_math
        --expt-relaxed-constexpr
    INCLUDES ${OCEAN_CONFIGURED} ${OCEAN}/kernels
    SOURCES
        ${CMAKE_CURRENT_SOURCE_DIR}/ocean/ocean_spgemm.cu
        ${OCEAN}/src/CSR.cpp
        ${OCEAN}/src/Utils.cpp
    DEPENDS ${OCEAN_HEADERS}
)

# ------------------------------------------------------------------------------
# spECK, HSMU-SpGEMM and AC-SpGEMM
include(speck/speck.cmake)
include(hsmu/hsmu.cmake)
include(acspgemm/acspgemm.cmake)
