SpMSpV benchmarks
=================

`spmspv.py` times z = A x, with A in CSC and x and z sparse, on every system
below. Each system is a C++ executable built from `harness`. All of them read
the same inputs and share the timing loop in `harness/harness.h`.

| Name in the CSV    | System                                    | Source                        |
|--------------------|-------------------------------------------|-------------------------------|
| `dense`            | Our dense variant                         | `src/cuda/kernels/spmspv`     |
| `esc`              | Our ESC variant, 32-bit sort              | `src/cuda/kernels/spmspv`     |
| `esc_min_bits`     | Our ESC variant, sort on the bits of m    | `src/cuda/kernels/spmspv`     |
| `hash`             | Our hash variant                          | `src/cuda/kernels/spmspv`     |
| `hash_dense`       | Our hash variant, flushed to a dense z    | `src/cuda/kernels/spmspv`     |
| `cusparse`         | cuSPARSE SpGEMM, x as a one-row matrix    | CUDA toolkit                  |
| `graphblast`       | GraphBLAST `vxm`                          | `third_party/graphblast`      |
| `lay_atomic_merge` | Li et al., atomic, load-balanced          | `third_party/spmspv-adaptive` |
| `lay_atomic_naive` | Li et al., atomic, direct                 | `third_party/spmspv-adaptive` |
| `lay_sort_merge`   | Li et al., sort-based, load-balanced      | `third_party/spmspv-adaptive` |
| `lay_sort_naive`   | Li et al., sort-based, direct             | `third_party/spmspv-adaptive` |

Setup
-----

Needs the CUDA toolkit with `nvcc` on your `PATH`, CMake and [uv].

```bash
git submodule update --init --recursive
uv sync
cmake -S benchmarks/harness -B build/harness
cmake --build build/harness -j
```

`uv sync` builds the extension, which `spmspv.py` uses to make the BFS
frontiers and the reference results. The CMake build puts `ours_spmspv`,
`grb_spmspv` and `lay_spmspv` in `build/harness`. It downloads CCCL and Boost,
both pinned by checksum.

Datasets
--------

`spmspv.py --suitesparse <directory>` reads Matrix Market files named
`<directory>/<name>/<name>.mtx`.

- SuiteSparse: the real-valued matrices of the [SuiteSparse Matrix Collection]
  in that layout. The results use the 327 with at least 1M nonzeros.
- SNAP: `uv run python benchmarks/datasets/snap.py <directory>` downloads 20
  graphs from [SNAP] and converts them.

Running
-------

```bash
# SuiteSparse: BFS frontiers and uniform vectors
uv run python benchmarks/spmspv.py --suitesparse <suitesparse> --min-nnz 1000000 \
    --csv benchmarks/results/suitesparse/spmspv.csv
# SNAP: every level of a BFS, and uniform vectors
uv run python benchmarks/spmspv.py --suitesparse <snap> --min-nnz 1000000 \
    --all-bfs-levels --csv benchmarks/results/snap/spmspv.csv
# Random matrices with a growing number of rows
uv run python benchmarks/spmspv.py --scaling --systems dense,esc,esc_min_bits,hash,hash_dense \
    --csv benchmarks/results/scaling/spmspv.csv
```

Run one benchmark at a time, with nothing else on the GPU. `--systems` selects
the systems, and `--harness` the directory of the executables if it is not
`build/harness`.

Plots
-----

Each plot is written as a `.pdf` and a `.png`, with its numbers in a `.txt`.

```bash
uv run python benchmarks/plot_spmspv.py benchmarks/results/suitesparse/spmspv.csv \
    --out benchmarks/results/suitesparse
uv run python benchmarks/plot_spmspv.py benchmarks/results/snap/spmspv.csv --bars \
    --out benchmarks/results/snap
uv run python benchmarks/plot_spmspv.py benchmarks/results/scaling/spmspv.csv --scaling \
    --out benchmarks/results/scaling
```

Timing
------

The time of a vector is the median of 5 calls, after one warmup call. The GPU
is synchronized before and after every call. A call covers the same work for
every system:

1. allocating the vectors that the system writes, from a CUDA memory pool
2. computing z
3. having nnz(z) on the host
4. freeing the vectors

`spmspv.py` checks every result against our ESC variant, computed through the
extension. A system fails on a vector if it crashes, prints nothing for 10
seconds, or returns a different z. Rows of z that sum to zero may be missing,
since the dense variants drop them.

Other systems
-------------

GraphBLAST and spmspv-adaptive (Li et al.) are submodules at fixed commits, and
their sources are not edited. The harness of each system includes headers from
`harness/<system>/shims` before theirs:

- `graphblast/shims/cub.cuh` replaces GraphBLAST's 2017 copy of CUB with the CUB
  of the CUDA toolkit.
- `graphblast/shims/grb_compat.h` and `lay/shims/lay_compat.h` define functions
  that newer CUDA toolkits removed.
- `lay/shims/helper_cuda.h` and `helper_functions.h` stand in for headers of the
  CUDA samples.
- `grb_compat.h` and `lay/shims/lay_malloc_fix.h` map `cudaMalloc` and
  `cudaFree` to the same kind of CUDA memory pool that our variants use.
  `lay_malloc_fix.h` also pads one allocation of spmspv-adaptive that is too
  small.

Differences from how the systems run on their own:

- GraphBLAST's output vector is constructed in every timed call.
- The kernels of Li et al. write into vectors of the caller, which the harness
  allocates in every timed call. Their atomic kernels do not return nnz(z), so
  the harness reads it from the prefix sum of their compaction.
- spmspv-adaptive has no trained kernel selector, so each kernel is timed on
  its own.

[SNAP]: https://snap.stanford.edu/data/
[SuiteSparse Matrix Collection]: https://sparse.tamu.edu
[uv]: https://docs.astral.sh/uv
