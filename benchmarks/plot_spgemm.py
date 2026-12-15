import argparse
import csv
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import plot_spmspv
from plot_spmspv import LABELS, failures, matrix_class, scatter, summary

# Our variants
OURS = ["esc", "block_esc", "hash_esc"]
# The other systems, apart from Nacho
BASELINES = ["cusparse", "ocean", "speck", "hsmu", "acspgemm"]


def load(paths: list[pathlib.Path], precision: str) -> dict[str, np.ndarray]:
    """Read the rows of one precision of the benchmark CSVs, as one array per
    column.

    A system that a CSV does not have counts as not run on its matrices.
    """
    rows = []
    for path in paths:
        with open(path, newline="") as f:
            rows += [row for row in csv.DictReader(f) if row["precision"] == precision]

    def times(column: str) -> np.ndarray:
        return np.array([float(row.get(column) or "nan") for row in rows])

    data = {"matrix": np.array([row["matrix"] for row in rows])}
    for name in ("m", "nnz", "products", "c_nnz"):
        data[name] = np.array([int(row[name]) for row in rows])
    for name in (
        "esc",
        "esc_wide_keys",
        "esc_one_sort",
        "block_esc",
        "block_esc_wide_keys",
        "block_esc_merge",
        "hash_esc",
        "hash_esc_wide_keys",
        "adaptive_esc",
        "adaptive_esc_merged",
        *BASELINES,
        "nacho",
    ):
        data[name] = times(f"{name}_ms")
    # The fastest of our variants on each matrix
    data["best"] = np.fmin.reduce([data[name] for name in OURS])
    data["class"] = np.array([matrix_class(row["kind"]) for row in rows])
    return data


def figure(data, series: list[str], stem: pathlib.Path, labels=LABELS):
    """Runtime of each series against the number of products, and a summary."""
    # Skip matrices where one of the series failed
    ok = np.ones(len(data["products"]), dtype=bool)
    for name in series:
        ok &= ~np.isnan(data[name])
    if not ok.any():
        return

    fig, ax = plt.subplots(figsize=(5.5, 3.0))
    scatter(ax, data, ok, series, labels)
    fig.tight_layout()
    for suffix in (".pdf", ".png"):
        fig.savefig(f"{stem}{suffix}", dpi=200)
    plt.close(fig)

    failed = failures({name: data[name] for name in series}, labels)
    pathlib.Path(f"{stem}.txt").write_text(summary(data, ok, failed, series, labels))
    print(f"wrote {stem}.pdf, .png and .txt")


def speedup_figure(data, ours: str, others: list[str], stem: pathlib.Path):
    """Speedup of ours over each other series, against the number of products."""
    every = np.ones(len(data["products"]), dtype=bool)
    plot_spmspv.speedup_figure(data, every, ours, others, stem)


def versus(data, ours: str, other: str, stem: pathlib.Path):
    """Plots of ours against one other series.

    <stem> has the runtimes and <stem>_speedup has the speedup of ours.
    """
    figure(data, [ours, other], stem)
    speedup_figure(data, ours, [other], pathlib.Path(f"{stem}_speedup"))


def plot(data, out: pathlib.Path):
    """All plots of the results of one precision."""

    def ran(names: list[str]) -> list[str]:
        """The systems that the benchmark ran."""
        return [name for name in names if not np.isnan(data[name]).all()]

    ours = ran(OURS)
    baselines = ran(BASELINES)
    figure(data, [*ours, *ran(["cusparse", "nacho"])], out / "spgemm")
    figure(data, ours, out / "spgemm_variants")
    # A sort of the columns of each row, against one sort of all products by
    # row and column
    versus(data, "esc", "esc_one_sort", out / "spgemm_esc_segments")
    # A sort of the products of each thread block, then of the rows left
    # open, against one sort of all products by row and column
    versus(data, "block_esc", "esc_one_sort", out / "spgemm_block_esc_segments")
    # Columns and sort keys with the bits needed for the columns of the
    # matrix, against the bits of any column
    versus(data, "esc", "esc_wide_keys", out / "spgemm_esc_keys")
    versus(data, "block_esc", "block_esc_wide_keys", out / "spgemm_block_esc_keys")
    versus(data, "hash_esc", "hash_esc_wide_keys", out / "spgemm_hash_esc_keys")
    # The radix sort of the thread blocks, against a merge sort
    versus(data, "block_esc", "block_esc_merge", out / "spgemm_block_esc_sort")
    # The thread blocks that hash and the ones that sort as two kernels,
    # against one kernel with both
    versus(
        data,
        "adaptive_esc",
        "adaptive_esc_merged",
        out / "spgemm_adaptive_esc_kernels",
    )
    # The thread blocks that choose, against the ones that all sort or all
    # hash
    for name in ("block_esc", "hash_esc"):
        versus(data, "adaptive_esc", name, out / f"spgemm_adaptive_esc_vs_{name}")

    # The best of our variants and each variant, against each other system
    others = [*baselines, *ran(["nacho"])]
    speedup_figure(data, "best", others, out / "spgemm_speedup")
    for other in baselines:
        versus(data, "best", other, out / f"spgemm_vs_{other}")
    for name in ours:
        speedup_figure(data, name, others, out / f"spgemm_{name}_speedup")
        for other in baselines:
            versus(data, name, other, out / f"spgemm_{name}_vs_{other}")
    # The other systems on this GPU, against cuSPARSE, which each of their
    # papers compares with
    for other in baselines:
        if other != "cusparse":
            versus(data, other, "cusparse", out / f"spgemm_{other}_vs_cusparse")

    figure(
        data,
        ["esc", "nacho"],
        out / "spgemm_vs_nacho",
        labels={"esc": "Ours", "nacho": "Nacho"},
    )


def main():
    parser = argparse.ArgumentParser(
        description="Plot benchmarks/spgemm.py results, into a directory per precision"
    )
    parser.add_argument("csv", type=pathlib.Path, nargs="+")
    parser.add_argument("--out", type=pathlib.Path, default=pathlib.Path("."))
    args = parser.parse_args()
    for precision in ("f32", "f64"):
        data = load(args.csv, precision)
        if len(data["matrix"]) == 0:
            continue
        out = args.out / precision
        out.mkdir(parents=True, exist_ok=True)
        plot(data, out)


if __name__ == "__main__":
    main()
