# ------------------------------------------------------------------------------
# AC-SpGEMM
# ------------------------------------------------------------------------------
# SpGEMM: build/harness/acspgemm_spgemm.
set(ACSPGEMM ${THIRD_PARTY}/acspgemm)

# The flags of AC-SpGEMM's CMakeLists.txt, and the sources of AC-SpGEMM's
# library that Multiply needs. AC-SpGEMM's setup.sh clones CUB 1.8 into its
# include/external. The build uses the CUB of CUDA 12.9 instead.
# acspgemm_pool.h gives AC-SpGEMM the memory pool of the benchmark.
file(GLOB_RECURSE ACSPGEMM_HEADERS ${ACSPGEMM}/include/*)
add_cuda12_executable(
    acspgemm_spgemm
    FLAGS
        -std=c++14 -DNDEBUG -D_FORCE_INLINES -DVERBOSE --expt-extended-lambda
        -use_fast_math --expt-relaxed-constexpr -lineinfo -Xcompiler -mlzcnt
        -include ${CMAKE_CURRENT_SOURCE_DIR}/acspgemm/shims/acspgemm_pool.h
    INCLUDES ${ACSPGEMM}/include
    SOURCES
        ${CMAKE_CURRENT_SOURCE_DIR}/acspgemm/acspgemm_spgemm.cu
        ${ACSPGEMM}/source/CSR.cpp
        ${ACSPGEMM}/source/dCSR.cpp
        ${ACSPGEMM}/source/device/memory.cpp
        ${ACSPGEMM}/source/device/Multiply.cu
    DEPENDS ${ACSPGEMM_HEADERS} acspgemm/shims/acspgemm_pool.h
)
