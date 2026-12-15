# ------------------------------------------------------------------------------
# HSMU-SpGEMM
# ------------------------------------------------------------------------------
set(HSMU ${THIRD_PARTY}/hsmu)
if (NOT EXISTS ${HSMU}/src/NHC_spgemm.cuh)
    message(FATAL_ERROR
        "The submodules are missing, run: git submodule update --init --recursive")
endif ()

# HSMU-SpGEMM is one translation unit, src/NHC_spgemm.cuh includes all of it
add_executable(hsmu_spgemm hsmu/hsmu_spgemm.cu)
target_include_directories(hsmu_spgemm PRIVATE ${HSMU}/src)
# HSMU-SpGEMM's Makefile has -O3, which the release build has too, and
# compute_86 and sm_86 for the GPU of its authors. The build is for the GPU
# of this machine. -w: the warnings are from HSMU-SpGEMM.
target_compile_options(
    hsmu_spgemm
    PRIVATE
    -w
    "SHELL:-include ${CMAKE_CURRENT_SOURCE_DIR}/hsmu/shims/hsmu_compat.h"
)
target_link_libraries(hsmu_spgemm PRIVATE CUDA::cudart CUDA::cusparse)
