import argparse
import contextlib
import csv
import os
import pathlib
import shlex
import signal
import subprocess
import tempfile
import threading

import numpy as np
import scipy.io
import scipy.sparse
from common import HARNESS, matrix_kind, matrix_size

# A system is killed if the warmup and the timed multiplications of a matrix
# take more than this many seconds, unless --timeout says otherwise. The
# slowest of our variants takes 0.2 seconds for one multiplication.
SYSTEM_S = 5
# After the timed multiplications, a system is killed if it takes more than
# this many seconds to copy C to the host and write it
WRITE_S = 300

# The types of the values that a system can compute in
PRECISIONS = {"f32": np.float32, "f64": np.float64}

# Every system is an executable of benchmarks/harness, run with these options,
# and has one or both precisions. An executable with both gets
# --precision <precision> after its options.
# Nacho's kernels take the number of thread blocks, and Nacho's own benchmarks
# run them with 256.
BOTH = ("f32", "f64")
SYSTEMS = {
    "esc": ("ours_spgemm --variant esc", BOTH),
    "esc_wide_keys": ("ours_spgemm --variant esc_wide_keys", BOTH),
    "esc_one_sort": ("ours_spgemm --variant esc_one_sort", BOTH),
    "esc_sort_reduce": ("ours_spgemm --variant esc_sort_reduce", BOTH),
    "block_esc": ("ours_spgemm --variant block_esc", BOTH),
    "block_esc_wide_keys": ("ours_spgemm --variant block_esc_wide_keys", BOTH),
    "block_esc_merge": ("ours_spgemm --variant block_esc_merge", BOTH),
    "block_esc_merge_runs": ("ours_spgemm --variant block_esc_merge_runs", BOTH),
    "hash_esc": ("ours_spgemm --variant hash_esc", BOTH),
    "hash_esc_wide_keys": ("ours_spgemm --variant hash_esc_wide_keys", BOTH),
    "hash_esc_sort_reduce": ("ours_spgemm --variant hash_esc_sort_reduce", BOTH),
    "adaptive_esc": ("ours_spgemm --variant adaptive_esc", BOTH),
    "adaptive_esc_merged": ("ours_spgemm --variant adaptive_esc_merged", BOTH),
    "cusparse": ("ours_spgemm --variant cusparse", BOTH),
    "nacho": ("nacho_spgemm --blocks 256", ("f32",)),
    "ocean": ("ocean_spgemm", ("f64",)),
    "speck": ("speck_spgemm", BOTH),
    "hsmu": ("hsmu_spgemm", ("f64",)),
    "acspgemm": ("acspgemm_spgemm", BOTH),
}
# The systems that are timed without --systems: our three variants and the
# other systems. The rest compare our variants with each other.
COMPARISON = [
    "esc",
    "block_esc",
    "hash_esc",
    "cusparse",
    "nacho",
    "ocean",
    "speck",
    "hsmu",
    "acspgemm",
]


def load_suitesparse(path: pathlib.Path) -> scipy.sparse.csr_array:
    """Load a Matrix Market file as a CSR matrix with sorted columns."""
    A = scipy.sparse.csr_array(scipy.io.mmread(path, spmatrix=False))
    A.sort_indices()
    return A


def count_products(A: scipy.sparse.csr_array, B: scipy.sparse.csr_array) -> int:
    """Number of products A(i, j) B(j, k) in A B."""
    return int(np.diff(B.indptr)[A.indices].sum(dtype=np.int64))


def write_matrix(path: str, A: scipy.sparse.csr_array):
    """m, n, nnz, then the pos, crd and val arrays of A in CSR.

    The values are in single precision, for every system.
    """
    with open(path, "wb") as f:
        np.array([*A.shape, A.nnz], dtype=np.int32).tofile(f)
        A.indptr.astype(np.int32).tofile(f)
        A.indices.astype(np.int32).tofile(f)
        A.data.astype(np.float32).tofile(f)


def read_result(path: str, shape: tuple[int, int], precision: str):
    """C as written by a system, or None if the file is incomplete."""
    with open(path, "rb") as f:
        head = np.fromfile(f, dtype=np.int32, count=2)
        if len(head) < 2 or head[0] != 0:
            return None
        nnz = int(head[1])
        pos = np.fromfile(f, dtype=np.int32, count=shape[0] + 1)
        crd = np.fromfile(f, dtype=np.int32, count=nnz)
        val = np.fromfile(f, dtype=PRECISIONS[precision], count=nnz)
    if len(pos) < shape[0] + 1 or len(val) < nnz:
        return None
    return pos, crd, val


def same_result(result, reference: scipy.sparse.csr_array, precision: str) -> bool:
    """Whether a result is the reference.

    The columns of each row must be sorted and without duplicates. The values
    may differ by the rounding of the precision. scipy drops the nonzeros that
    sum to zero, so a result may have nonzeros that the reference does not
    have, with a value of about zero. It must have every nonzero of the
    reference.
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

    # The nonzeros of the reference that the result has
    ones = np.ones(len(crd), dtype=np.int8)
    has = scipy.sparse.csr_array((ones, crd, pos), shape=(m, n))
    wants = scipy.sparse.csr_array(
        (np.ones(reference.nnz, dtype=np.int8), reference.indices, reference.indptr),
        shape=(m, n),
    )
    if wants.multiply(has).nnz != reference.nnz:
        return False

    C = scipy.sparse.csr_array((val.astype(np.float64), crd, pos), shape=(m, n))
    rounding = {"f32": 1e-3, "f64": 1e-9}[precision]
    tolerance = rounding * np.abs(reference.data).max(initial=0)
    return bool(np.abs((C - reference).data).max(initial=0) <= tolerance)


def run_system(
    command: str,
    directory: str,
    reference: scipy.sparse.csr_array,
    precision: str,
    timeout: int,
):
    """Median time in ms of a system on C = A B, or why it failed, as a string.

    The system is run as `<exe> <directory> [options]`, see
    benchmarks/harness/spgemm.h. It fails if it crashes, has not done its
    timed calls after `timeout` seconds, or returns a C that differs from the
    reference.
    """
    exe, *options = shlex.split(command)
    pathlib.Path(f"{directory}/C.bin").unlink(missing_ok=True)
    process = subprocess.Popen(
        [exe, directory, *options],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
    )
    # A system prints TIMED after its timed calls, and then copies C to the
    # host and writes it. The limit is on the multiplications, not on the
    # size of C.
    limit = threading.Timer(timeout, process.kill)
    limit.start()
    result = None
    for line in process.stdout:
        if line.strip() == "TIMED":
            limit.cancel()
            limit = threading.Timer(WRITE_S, process.kill)
            limit.start()
        if "RESULT" in line:
            result = line
    code = process.wait()
    limit.cancel()
    if code == -signal.SIGKILL:
        return "timeout"
    if code != 0 or result is None:
        return "crashed"
    _, status, ms = result.split()
    if int(status) != 0 or not pathlib.Path(f"{directory}/C.bin").exists():
        return "error"
    C = read_result(f"{directory}/C.bin", reference.shape, precision)
    if C is None or not same_result(C, reference, precision):
        return "wrong C"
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
    parser.add_argument(
        "--timeout",
        type=int,
        default=SYSTEM_S,
        help="seconds that a system has for the timed calls on one matrix",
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
        default=",".join(COMPARISON),
        help="comma separated systems to time, of " + ", ".join(SYSTEMS),
    )
    parser.add_argument(
        "--precisions",
        default=",".join(PRECISIONS),
        help="comma separated precisions, f32 and f64: a matrix has one row "
        "per precision, with the systems that have the precision",
    )
    args = parser.parse_args()
    precisions = args.precisions.split(",")
    # The command of each system in each precision that it has
    systems = {}
    for name in args.systems.split(","):
        command, has = SYSTEMS[name]
        exe, *options = command.split()
        if not (args.harness / exe).exists():
            parser.error(f"{args.harness / exe} is missing, see benchmarks/README.md")
        systems[name] = {}
        for precision in has:
            flag = ["--precision", precision] if len(has) > 1 else []
            systems[name][precision] = shlex.join(
                [str(args.harness / exe), *options, *flag]
            )

    if args.matrices is not None:
        names = args.matrices.split(",")
    else:
        # A matrix has at least about as many products as nonzeros
        names = square_matrices(args.suitesparse, args.min_nnz, args.max_products)

    with contextlib.ExitStack() as stack:
        writer = None
        if args.csv is not None:
            fields = ["matrix", "kind", "precision", "m", "nnz", "products", "c_nnz"]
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
            # The systems read the values of A in single precision. The
            # reference is in double precision, so that the rounding is that
            # of the system.
            A = A.astype(np.float32).astype(np.float64)
            reference = scipy.sparse.csr_array(A @ A)
            largest = np.abs(reference.data).max(initial=0)
            if largest > np.finfo(np.float32).max:
                print(f"{name}: skipped, C overflows single precision", flush=True)
                continue

            with tempfile.TemporaryDirectory() as directory:
                write_matrix(f"{directory}/A.bin", A)
                os.link(f"{directory}/A.bin", f"{directory}/B.bin")
                for precision in precisions:
                    row = {
                        "matrix": name,
                        "kind": matrix_kind(path),
                        "precision": precision,
                        "m": A.shape[0],
                        "nnz": A.nnz,
                        "products": products,
                        "c_nnz": reference.nnz,
                    }
                    cells = []
                    for system, commands in systems.items():
                        row[f"{system}_ms"] = ""
                        if precision not in commands:
                            continue
                        ms = run_system(
                            commands[precision],
                            directory,
                            reference,
                            precision,
                            args.timeout,
                        )
                        if isinstance(ms, float):
                            row[f"{system}_ms"] = ms
                            cells.append(f"{system} {ms:.3f}")
                        else:
                            cells.append(f"{system} failed ({ms})")
                    print(
                        f"{name}, {precision}: m {row['m']}, nnz {row['nnz']}, "
                        f"products {products}, nnz(C) {row['c_nnz']}: "
                        + ", ".join(cells),
                        flush=True,
                    )
                    if writer is not None:
                        writer.writerow(row)


if __name__ == "__main__":
    main()
