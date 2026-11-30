"""Task 3: plot the percentage of recovered packets vs. p (one figure).

Reads results.csv (written by simulate.py) and saves figure.png:
  * markers = simulation (N packets per p)
  * lines   = theory, drawn on a dense grid of p so the curves are smooth
  * p on a log-scale x-axis, as the assignment asks

Run:
    python plot.py                    # Task 3: uncoded and Hamming(7,4) -> figure.png
    python plot.py --bonus            # bonus: adds Hamming(15,11)       -> figure_bonus.png
"""

import argparse
import csv

import matplotlib
matplotlib.use("Agg")  # draw to a file; works in Colab and on machines without a display
import matplotlib.pyplot as plt
import numpy as np

from simulate import theory_coded, theory_coded_15_11, theory_uncoded

COLOR_UNCODED = "#257de0"  # blue
COLOR_CODED = "#f47230"    # orange
COLOR_15 = "#00a383"       # aqua (bonus)
TEXT = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e5e5e5"


def read_results(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    col = lambda name: np.array([float(r[name]) for r in rows])
    coded15 = col("coded15_sim") if "coded15_sim" in rows[0] else None   # bonus column, if simulated
    return col("p"), col("uncoded_sim"), col("coded_sim"), coded15


def main():
    parser = argparse.ArgumentParser(description="Plot Task 3 figure from results.csv")
    parser.add_argument("--results", default="results.csv")
    parser.add_argument("--out", default=None, help="output file (default figure.png, or figure_bonus.png with --bonus)")
    parser.add_argument("--bonus", action="store_true", help="also draw Hamming(15,11)")
    parser.add_argument("--packets", type=int, default=10_000, help="N used in simulate.py (for the subtitle)")
    args = parser.parse_args()

    p_sim, uncoded_sim, coded_sim, coded15_sim = read_results(args.results)
    if not args.bonus:
        coded15_sim = None            # Task 3 figure: uncoded and Hamming(7,4) only
    elif coded15_sim is None:
        raise SystemExit("results.csv has no Hamming(15,11) columns: run simulate.py first")
    if args.out is None:
        args.out = "figure_bonus.png" if args.bonus else "figure.png"
    p_line = np.logspace(-4, -1, 400)  # dense grid for smooth theory curves

    fig, ax = plt.subplots(figsize=(9, 5.5), dpi=150)

    # Theory: lines
    ax.plot(p_line, 100 * theory_uncoded(p_line), color=COLOR_UNCODED, lw=2,
            label="Uncoded, theory: $(1-p)^{256}$")
    ax.plot(p_line, 100 * theory_coded(p_line), color=COLOR_CODED, lw=2,
            label="Hamming(7,4), theory: $[(1-p)^7 + 7p(1-p)^6]^{64}$")
    if coded15_sim is not None:
        ax.plot(p_line, 100 * theory_coded_15_11(p_line), color=COLOR_15, lw=2,
                label="Hamming(15,11), theory: $[(1-p)^{15} + 15p(1-p)^{14}]^{24}$")

    # Simulation: markers with a white ring so they stay visible on top of the line
    ax.plot(p_sim, 100 * uncoded_sim, "o", ms=8, color=COLOR_UNCODED, mec="white", mew=1.5,
            label="Uncoded, simulation")
    ax.plot(p_sim, 100 * coded_sim, "s", ms=8, color=COLOR_CODED, mec="white", mew=1.5,
            label="Hamming(7,4), simulation")
    if coded15_sim is not None:
        ax.plot(p_sim, 100 * coded15_sim, "^", ms=9, color=COLOR_15, mec="white", mew=1.5,
                label="Hamming(15,11), simulation")

    ax.set_xscale("log")
    ax.set_xlim(8e-5, 1.25e-1)
    ax.set_ylim(-3, 103)
    ax.set_yticks(range(0, 101, 20))
    ax.set_xlabel("Bit-flip probability p (log scale)", color=TEXT)
    ax.set_ylabel("Packets recovered (%)", color=TEXT)
    title = "Recovered packets vs. channel error probability"
    if args.bonus:
        title += "  (bonus: with Hamming(15,11))"
    ax.set_title(title, color=TEXT, loc="left", fontsize=13, pad=22)
    ax.text(0, 1.02, f"k = 256 data bits per packet, N = {args.packets:,} packets per p, BSC(p)",
            transform=ax.transAxes, color=TEXT_SECONDARY, fontsize=9.5)

    # Recessive grid and axes
    ax.grid(True, which="major", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bdbdbd")
    ax.tick_params(colors=TEXT_SECONDARY)

    # Direct labels on the curves, so identity isn't color-only
    ax.text(1.6e-3, 100 * theory_uncoded(1.6e-3) - 9, "Uncoded (256 bits sent)",
            color=TEXT, fontsize=10, ha="right")
    ax.text(1.2e-2, 100 * theory_coded(1.2e-2) + 4, "Hamming(7,4) (448 bits sent)",
            color=TEXT, fontsize=10, ha="left")
    if coded15_sim is not None:
        ax.text(6.5e-3, 100 * theory_coded_15_11(6.5e-3) - 8, "Hamming(15,11)\n(360 bits sent)",
                color=TEXT, fontsize=10, ha="right")

    ax.legend(loc="lower left", frameon=False, fontsize=9, labelcolor=TEXT)
    fig.tight_layout()
    fig.savefig(args.out, facecolor="white")
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
