# ------------------------------------------------------------------------------
# spECK
# ------------------------------------------------------------------------------
# SpGEMM: build/harness/speck_spgemm. The submodule is the cuda11 branch of
# spECK, which its readme says to use for CUDA 11 and newer.
set(SPECK ${THIRD_PARTY}/speck)

# spECK is set up for a GPU by two constants in its include/Multiply.h, see
# its readme: the bytes of shared memory that a thread block has by default,
# and the bytes that a thread block can ask for. The defaults are for an
# RTX 5090. The build sets the constants in a copy of Multiply.h, which comes
# first on the include path.
set(SPECK_STATIC_MEM_PER_BLOCK 49152 CACHE STRING
    "spECK_STATIC_MEM_PER_BLOCK of spECK")
set(SPECK_DYNAMIC_MEM_PER_BLOCK 101376 CACHE STRING
    "spECK_DYNAMIC_MEM_PER_BLOCK of spECK")

set(SPECK_CONFIGURED ${CMAKE_CURRENT_BINARY_DIR}/speck_configured)
file(READ ${SPECK}/include/Multiply.h SPECK_MULTIPLY)
foreach (constant STATIC_MEM_PER_BLOCK DYNAMIC_MEM_PER_BLOCK)
    if (NOT SPECK_MULTIPLY MATCHES "spECK_${constant} *{[0-9]+}")
        message(FATAL_ERROR "Failed to set spECK_${constant} in spECK's Multiply.h")
    endif ()
    string(
        REGEX REPLACE
        "spECK_${constant} *{[0-9]+}"
        "spECK_${constant}{${SPECK_${constant}}}"
        SPECK_MULTIPLY
        "${SPECK_MULTIPLY}"
    )
endforeach ()
file(WRITE ${SPECK_CONFIGURED}/Multiply.h "${SPECK_MULTIPLY}")

# The flags of spECK's CMake file for a release build, and the sources of
# spECK's library that the multiplication needs. speck_pool.h gives spECK the
# memory pool of the benchmark, and speck/shims has a header of the CUDA
# toolkit that the downloaded CUDA 12.9 lacks.
#
# -maxrregcount=128 is not a flag of spECK. CUDA 12.9 compiles spECK's
# sorting kernel for single precision with 130 registers per thread, and its
# thread blocks of 512 threads can have 128, so the kernel fails to launch
# without the flag. No other kernel of spECK with more than 256 threads per
# block has more than 64 registers.
file(GLOB_RECURSE SPECK_HEADERS ${SPECK}/include/*)
add_cuda12_executable(
    speck_spgemm
    FLAGS
        -std=c++17 -DNDEBUG -D_FORCE_INLINES --expt-extended-lambda
        -use_fast_math --expt-relaxed-constexpr -maxrregcount=128
        -include ${CMAKE_CURRENT_SOURCE_DIR}/speck/shims/speck_pool.h
    INCLUDES
        ${SPECK_CONFIGURED}
        ${CMAKE_CURRENT_SOURCE_DIR}/speck/shims
        ${SPECK}/include
    SOURCES
        ${CMAKE_CURRENT_SOURCE_DIR}/speck/speck_spgemm.cu
        ${SPECK}/source/GPU/Multiply.cu
        ${SPECK}/source/GPU/memory.cpp
        ${SPECK}/source/dCSR.cpp
        ${SPECK}/source/CSR.cpp
    DEPENDS ${SPECK_HEADERS} speck/shims/speck_pool.h speck/shims/npp.h
)
