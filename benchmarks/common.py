import pathlib

# Where `cmake -S benchmarks/harness -B build/harness` puts the executables
HARNESS = pathlib.Path(__file__).resolve().parent.parent / "build" / "harness"


def matrix_kind(path: pathlib.Path) -> str:
    """The "kind" in the header of a SuiteSparse Matrix Market file."""
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            if not line.startswith("%"):
                break
            if line[1:].strip().startswith("kind:"):
                return line.split("kind:", 1)[1].strip()
    return ""


def matrix_size(path: pathlib.Path) -> tuple[int, int, int]:
    """Rows, columns and nonzeros of a Matrix Market file, from its header.

    The nonzeros of a symmetric matrix are counted twice, which is an upper
    bound.
    """
    with open(path, "rb") as f:
        symmetry = f.readline().split()[4]
        line = f.readline()
        while line.startswith(b"%"):
            line = f.readline()
    m, n, nnz = map(int, line.split())
    return m, n, nnz * (1 if symmetry == b"general" else 2)
