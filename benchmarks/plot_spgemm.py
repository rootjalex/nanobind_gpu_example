import argparse
import csv
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from plot_spmspv import (
    COLORS,
    LABELS,
    failures,
    label_log_axis,
    matrix_class,
    scatter,
    stats,
    summary,
)

# Thread blocks in Nacho's own benchmarks
NACHO_BLOCKS = 256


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
    for name in ("esc", "cusparse"):
        data[name] = times(f"{name}_ms")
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
    fig, ax = plt.subplots(figsize=(5.5, 3.0))
    lines = [f"speedup of {LABELS[ours]}, on the matrices where both ran"]
    speedups = {}
    for other in others:
        ok = ~np.isnan(data[ours]) & ~np.isnan(data[other])
        speedups[other] = data[other][ok] / data[ours][ok]
        ax.scatter(
            data["products"][ok],
            speedups[other],
            color=COLORS[other],
            s=5,
            linewidths=0,
            alpha=0.8,
            label=LABELS[other],
        )
        faster = int((speedups[other] > 1).sum())
        lines.append(f"  over {LABELS[other]}: {stats(speedups[other])}")
        lines.append(f"    faster on {faster} of {ok.sum()}")
    ax.axhline(1, color="black", linewidth=0.8)
    ax.set_xscale("log")
    # A linear axis, unless the speedups are too far apart to read on one
    values = np.concatenate(list(speedups.values()))
    if values.max() / values.min() > 10:
        ax.set_yscale("log")
        label_log_axis(ax.yaxis, *ax.get_ylim())
    ax.set_xlabel("Partial products")
    ax.set_ylabel("Speedup")
    ax.grid(True, color="#DDDDDD", linewidth=0.6)
    ax.set_axisbelow(True)
    # Above the axes, so that no point is hidden
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=len(others),
        fontsize=8,
        frameon=False,
        markerscale=2,
    )
    fig.tight_layout()
    for suffix in (".pdf", ".png"):
        fig.savefig(f"{stem}{suffix}", dpi=200)
    plt.close(fig)

    names = [ours, *others]
    lines += ["", *failures({name: data[name] for name in names}, LABELS)]
    pathlib.Path(f"{stem}.txt").write_text("\n".join(lines) + "\n")
    print(f"wrote {stem}.pdf, .png and .txt")


def main():
    parser = argparse.ArgumentParser(description="Plot benchmarks/spgemm.py results")
    parser.add_argument("csv", type=pathlib.Path, nargs="+")
    parser.add_argument("--out", type=pathlib.Path, default=pathlib.Path("."))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    data = load(args.csv)

    figure(data, ["esc", "cusparse", "nacho"], args.out / "spgemm")
    figure(data, ["esc", "cusparse"], args.out / "spgemm_vs_cusparse")
    figure(
        data,
        ["esc", "nacho"],
        args.out / "spgemm_vs_nacho",
        labels={"esc": "Ours", "nacho": "Nacho"},
    )
    speedup_figure(data, "esc", ["cusparse", "nacho"], args.out / "spgemm_speedup")

    # The matrices that every block count of Nacho was run on
    tuned = {name: values[data["all_blocks"]] for name, values in data.items()}
    figure(tuned, ["nacho", "nacho_tuned"], args.out / "spgemm_nacho_blocks")
    speedup_figure(
        tuned, "esc", ["nacho", "nacho_tuned"], args.out / "spgemm_speedup_nacho"
    )


if __name__ == "__main__":
    main()
