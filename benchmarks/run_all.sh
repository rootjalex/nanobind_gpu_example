#!/usr/bin/env bash
# Runs every benchmark, one at a time, and then makes the plots.
#
#   benchmarks/run_all.sh <suitesparse> <snap>
#
# The results are written to benchmarks/results. Nothing else should use the
# GPU while this runs. See benchmarks/README.md for the setup.
set -euo pipefail

if [ $# -ne 2 ]; then
    echo "Usage: $0 <suitesparse> <snap>" >&2
    exit 1
fi
suitesparse=$1
snap=$2
cd "$(dirname "$0")/.."
results=benchmarks/results
mkdir -p $results/suitesparse $results/snap $results/scaling

# SpGEMM on SuiteSparse: C = A A for every square matrix, in f32 and in f64
uv run python benchmarks/spgemm.py --suitesparse "$suitesparse" --min-nnz 0 \
    --csv $results/suitesparse/spgemm.csv > $results/suitesparse/spgemm.log
# SpMSpV on SuiteSparse: BFS frontiers and uniform vectors
uv run python benchmarks/spmspv.py --suitesparse "$suitesparse" --min-nnz 1000000 \
    --csv $results/suitesparse/spmspv.csv > $results/suitesparse/spmspv.log
# SpMSpV on SNAP: every level of a BFS, and uniform vectors
uv run python benchmarks/spmspv.py --suitesparse "$snap" --min-nnz 1000000 \
    --all-bfs-levels --csv $results/snap/spmspv.csv > $results/snap/spmspv.log
# SpMSpV on random matrices with a growing number of rows
uv run python benchmarks/spmspv.py --scaling \
    --systems dense,esc,esc_min_bits,block_esc,block_esc_min_bits,hash,hash_dense \
    --csv $results/scaling/spmspv.csv > $results/scaling/spmspv.log

uv run python benchmarks/plot_spgemm.py $results/suitesparse/spgemm.csv \
    --out $results/suitesparse
uv run python benchmarks/plot_spmspv.py $results/suitesparse/spmspv.csv \
    --out $results/suitesparse
uv run python benchmarks/plot_spmspv.py $results/snap/spmspv.csv --bars \
    --out $results/snap
uv run python benchmarks/plot_spmspv.py $results/scaling/spmspv.csv --scaling \
    --out $results/scaling
