import argparse
import contextlib
import csv
import os
import pathlib
import shlex
import subprocess
import tempfile

import numpy as np
import scipy.io
import scipy.sparse
from common import HARNESS, matrix_kind, matrix_size

# A system is killed after this long on one matrix
SYSTEM_S = 600

# Every system is an executable of benchmarks/harness, run with these options.
# Nacho's own benchmarks run its kernels with 256 thread blocks. The other
# block counts are for the best time that Nacho can reach on a matrix.
SYSTEMS = {
    "esc": "ours_spgemm --variant esc",
    "esc_wide_keys": "ours_spgemm --variant esc_wide_keys",
    "block_esc": "ours_spgemm --variant block_esc",
    "block_esc_wide_keys": "ours_spgemm --variant block_esc_wide_keys",
    "block_esc_merge": "ours_spgemm --variant block_esc_merge",
    "hash_esc": "ours_spgemm --variant hash_esc",
    "hash_esc_wide_keys": "ours_spgemm --variant hash_esc_wide_keys",
    "adaptive_esc": "ours_spgemm --variant adaptive_esc",
    "adaptive_esc_merged": "ours_spgemm --variant adaptive_esc_merged",
    "cusparse": "ours_spgemm --variant cusparse",
    "nacho_256": "nacho_spgemm --blocks 256",
    "nacho_1024": "nacho_spgemm --blocks 1024",
    "nacho_4096": "nacho_spgemm --blocks 4096",
    "nacho_16384": "nacho_spgemm --blocks 16384",
    "nacho_65536": "nacho_spgemm --blocks 65536",
    "nacho_262144": "nacho_spgemm --blocks 262144",
}


def load_suitesparse(path: pathlib.Path) -> scipy.sparse.csr_array:
    """Load a Matrix Market file as a CSR matrix with sorted columns."""
    A = scipy.sparse.csr_array(scipy.io.mmread(path, spmatrix=False))
    A.sort_indices()
    return A


def count_products(A: scipy.sparse.csr_array, B: scipy.sparse.csr_array) -> int:
    """Number of products A(i, j) B(j, k) in A B."""
    return int(np.diff(B.indptr)[A.indices].sum(dtype=np.int64))


def write_matrix(path: str, A: scipy.sparse.csr_array):
    """m, n, nnz, then the pos, crd and val arrays of A in CSR."""
    with open(path, "wb") as f:
        np.array([*A.shape, A.nnz], dtype=np.int32).tofile(f)
        A.indptr.astype(np.int32).tofile(f)
        A.indices.astype(np.int32).tofile(f)
        A.data.astype(np.float32).tofile(f)


def read_result(path: str, shape: tuple[int, int]):
    """C as written by a system, or None if the file is incomplete."""
    with open(path, "rb") as f:
        head = np.fromfile(f, dtype=np.int32, count=2)
        if len(head) < 2 or head[0] != 0:
            return None
        nnz = int(head[1])
        pos = np.fromfile(f, dtype=np.int32, count=shape[0] + 1)
        crd = np.fromfile(f, dtype=np.int32, count=nnz)
        val = np.fromfile(f, dtype=np.float32, count=nnz)
    if len(pos) < shape[0] + 1 or len(val) < nnz:
        return None
    return pos, crd, val


def same_result(result, reference: scipy.sparse.csr_array) -> bool:
    """Whether a result is the reference.

    The columns of each row must be sorted and without duplicates. The values
    may differ by rounding. scipy drops the nonzeros that sum to zero, so
    a result may have nonzeros that the reference does not have, with a value
    of about zero.
    """
    pos, crd, val = result
    m, n = reference.shape
    if pos[0] != 0 or pos[-1] != len(crd) or np.any(np.diff(pos) < 0):
        return False
    if len(crd) > 0 and (crd.min() < 0 or crd.max() >= n):
        return False
    rows = np.repeat(np.arange(m, dtype=np.int64), np.diff(pos))
    if np.any(np.diff(rows * n + crd) <= 0):
        return False

    C = scipy.sparse.csr_array((val.astype(np.float64), crd, pos), shape=(m, n))
    tolerance = 1e-3 * np.abs(reference.data).max(initial=0)
    return bool(np.abs((C - reference).data).max(initial=0) <= tolerance)


def run_system(command: str, directory: str, reference: scipy.sparse.csr_array):
    """Median time in ms of a system on C = A B, or "" if it fails.

    The system is run as `<exe> <directory> [options]`, see
    benchmarks/harness/spgemm.h. It fails if it crashes, runs for more than
    SYSTEM_S seconds, or returns a C that differs from the reference.
    """
    exe, *options = shlex.split(command)
    pathlib.Path(f"{directory}/C.bin").unlink(missing_ok=True)
    try:
        process = subprocess.run(
            [exe, directory, *options],
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=SYSTEM_S,
        )
    except subprocess.TimeoutExpired:
        return ""
    lines = [line for line in process.stdout.splitlines() if "RESULT" in line]
    if process.returncode != 0 or not lines:
        return ""
    _, status, ms = lines[-1].split()
    if int(status) != 0 or not pathlib.Path(f"{directory}/C.bin").exists():
        return ""
    result = read_result(f"{directory}/C.bin", reference.shape)
    if result is None or not same_result(result, reference):
        return ""
    return float(ms)


def square_matrices(directory: pathlib.Path, min_nnz: int, max_nnz: int):
    """Names of the square matrices in a range of nonzeros, smallest first."""
    sizes = []
    for path in directory.glob("*/*.mtx"):
        m, n, nnz = matrix_size(path)
        if m == n and min_nnz <= nnz <= max_nnz:
            sizes.append((nnz, path.parent.name))
    return [name for _, name in sorted(sizes)]


def main():
    parser = argparse.ArgumentParser(
        description="SpGEMM benchmark, C = A A in CSR, times in ms"
    )
    parser.add_argument(
        "--suitesparse",
        type=pathlib.Path,
        required=True,
        help="directory with <name>/<name>.mtx files",
    )
    parser.add_argument("--matrices", help="comma separated matrix names")
    parser.add_argument(
        "--min-nnz",
        type=int,
        default=1_000_000,
        help="without --matrices, use every square matrix with at least this "
        "many nonzeros",
    )
    parser.add_argument(
        "--max-products",
        type=int,
        default=1_000_000_000,
        help="skip the matrices with more partial products than this",
    )
    parser.add_argument("--csv", type=pathlib.Path, help="also write the rows here")
    parser.add_argument(
        "--harness",
        type=pathlib.Path,
        default=HARNESS,
        help="directory with the executables of benchmarks/harness "
        "(default: build/harness)",
    )
    parser.add_argument(
        "--systems",
        default=",".join(SYSTEMS),
        help="comma separated systems to time",
    )
    args = parser.parse_args()
    systems = {}
    for name in args.systems.split(","):
        exe, *options = SYSTEMS[name].split()
        if not (args.harness / exe).exists():
            parser.error(f"{args.harness / exe} is missing, see benchmarks/README.md")
        systems[name] = shlex.join([str(args.harness / exe), *options])

    if args.matrices is not None:
        names = args.matrices.split(",")
    else:
        # A matrix has at least about as many products as nonzeros
        names = square_matrices(args.suitesparse, args.min_nnz, args.max_products)

    with contextlib.ExitStack() as stack:
        writer = None
        if args.csv is not None:
            fields = ["matrix", "kind", "m", "nnz", "products", "c_nnz"]
            fields += [f"{name}_ms" for name in systems]
            # Line buffered, so a crash keeps the finished rows
            csv_file = stack.enter_context(open(args.csv, "w", newline="", buffering=1))
            writer = csv.DictWriter(csv_file, fieldnames=fields)
            writer.writeheader()

        for name in names:
            path = args.suitesparse / name / f"{name}.mtx"
            A = load_suitesparse(path)
            products = count_products(A, A)
            if products > args.max_products:
                print(f"{name}: skipped, {products} products", flush=True)
                continue
            # In double precision, so that the rounding is that of the system
            reference = scipy.sparse.csr_array(A.astype(np.float64) @ A)
            # The systems compute in single precision
            largest = np.abs(reference.data).max(initial=0)
            if largest > np.finfo(np.float32).max:
                print(f"{name}: skipped, C overflows single precision", flush=True)
                continue
            row = {
                "matrix": name,
                "kind": matrix_kind(path),
                "m": A.shape[0],
                "nnz": A.nnz,
                "products": products,
                "c_nnz": reference.nnz,
            }

            with tempfile.TemporaryDirectory() as directory:
                write_matrix(f"{directory}/A.bin", A)
                os.link(f"{directory}/A.bin", f"{directory}/B.bin")
                for system, command in systems.items():
                    row[f"{system}_ms"] = run_system(command, directory, reference)

            cells = []
            for system in systems:
                ms = row[f"{system}_ms"]
                cells.append(f"{system} {ms:.3f}" if ms != "" else f"{system} failed")
            print(
                f"{name}: m {row['m']}, nnz {row['nnz']}, products {products}, "
                f"nnz(C) {row['c_nnz']}: " + ", ".join(cells),
                flush=True,
            )
            if writer is not None:
                writer.writerow(row)


if __name__ == "__main__":
    main()
