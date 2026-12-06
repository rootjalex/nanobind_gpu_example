import argparse
import csv
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import plot_spmspv
from plot_spmspv import LABELS, failures, matrix_class, scatter, summary

# Thread blocks in Nacho's own benchmarks
NACHO_BLOCKS = 256
# Our variants
OURS = ["esc", "block_esc", "hash_esc", "adaptive_esc"]


def load(paths: list[pathlib.Path]) -> dict[str, np.ndarray]:
    """Read the benchmark CSVs as one array per column.

    A system that a CSV does not have counts as not run on its matrices.
    """
    rows = []
    for path in paths:
        with open(path, newline="") as f:
            rows += list(csv.DictReader(f))

    def times(column: str) -> np.ndarray:
        return np.array([float(row.get(column) or "nan") for row in rows])

    data = {"matrix": np.array([row["matrix"] for row in rows])}
    for name in ("m", "nnz", "products", "c_nnz"):
        data[name] = np.array([int(row[name]) for row in rows])
    for name in (
        "esc",
        "esc_wide_keys",
        "block_esc",
        "block_esc_wide_keys",
        "block_esc_merge",
        "hash_esc",
        "hash_esc_wide_keys",
        "adaptive_esc",
        "adaptive_esc_merged",
        "cusparse",
    ):
        data[name] = times(f"{name}_ms")
    # The fastest of our variants on each matrix
    data["best"] = np.fmin.reduce([data[name] for name in OURS])
    # Nacho with the block count of its benchmarks, and with the best one on
    # the matrices where every block count ran
    blocks = sorted({name for row in rows for name in row if name.startswith("nacho_")})
    nacho = np.stack([times(name) for name in blocks])
    data["nacho"] = times(f"nacho_{NACHO_BLOCKS}_ms")
    data["nacho_tuned"] = nacho.min(axis=0)
    data["all_blocks"] = np.array([all(name in row for name in blocks) for row in rows])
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


def main():
    parser = argparse.ArgumentParser(description="Plot benchmarks/spgemm.py results")
    parser.add_argument("csv", type=pathlib.Path, nargs="+")
    parser.add_argument("--out", type=pathlib.Path, default=pathlib.Path("."))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    data = load(args.csv)

    # Our variants that the benchmark ran
    ours = [name for name in OURS if not np.isnan(data[name]).all()]
    figure(data, [*ours, "cusparse", "nacho"], args.out / "spgemm")
    figure(data, ours, args.out / "spgemm_variants")
    # Columns and sort keys with the bits needed for the columns of the
    # matrix, against the bits of any column
    versus(data, "esc", "esc_wide_keys", args.out / "spgemm_esc_keys")
    versus(
        data,
        "block_esc",
        "block_esc_wide_keys",
        args.out / "spgemm_block_esc_keys",
    )
    versus(data, "hash_esc", "hash_esc_wide_keys", args.out / "spgemm_hash_esc_keys")
    # The radix sort of the thread blocks, against a merge sort
    versus(
        data,
        "block_esc",
        "block_esc_merge",
        args.out / "spgemm_block_esc_sort",
    )
    # The thread blocks that hash and the ones that sort as two kernels,
    # against one kernel with both
    versus(
        data,
        "adaptive_esc",
        "adaptive_esc_merged",
        args.out / "spgemm_adaptive_esc_kernels",
    )
    # The thread blocks that choose, against the ones that all sort or all
    # hash
    for name in ("block_esc", "hash_esc"):
        versus(data, "adaptive_esc", name, args.out / f"spgemm_adaptive_esc_vs_{name}")
    versus(data, "best", "cusparse", args.out / "spgemm_vs_cusparse")
    speedup_figure(data, "best", ["cusparse", "nacho"], args.out / "spgemm_speedup")
    for name in ours:
        versus(data, name, "cusparse", args.out / f"spgemm_{name}_vs_cusparse")
        speedup_figure(
            data, name, ["cusparse", "nacho"], args.out / f"spgemm_{name}_speedup"
        )
    figure(
        data,
        ["esc", "nacho"],
        args.out / "spgemm_vs_nacho",
        labels={"esc": "Ours", "nacho": "Nacho"},
    )

    # The matrices that every block count of Nacho was run on
    tuned = {name: values[data["all_blocks"]] for name, values in data.items()}
    figure(tuned, ["nacho", "nacho_tuned"], args.out / "spgemm_nacho_blocks")
    speedup_figure(tuned, "esc", ["nacho_tuned"], args.out / "spgemm_speedup_nacho")


if __name__ == "__main__":
    main()
