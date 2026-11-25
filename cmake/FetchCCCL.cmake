# cuda::hash is not in a CCCL release yet, so use a pinned commit of CCCL main
# instead of the CCCL in the CUDA toolkit
include(FetchContent)
set(CCCL_COMMIT 66c54534566657584ea83c3e90d58c061e647716)
FetchContent_Declare(
    CCCL
    URL https://github.com/NVIDIA/cccl/archive/${CCCL_COMMIT}.tar.gz
    URL_HASH SHA256=7ac57ceb8cd6269046b8af90f83782825a98b477761f6fd1bf48f2ed0f72b24a
)
FetchContent_MakeAvailable(CCCL)
