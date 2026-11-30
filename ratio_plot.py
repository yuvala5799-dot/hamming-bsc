"""Presentation figure: how many times more packets Hamming(7,4) recovers than uncoded.

ratio(p) = P_coded(p) / P_uncoded(p)

Hamming sends 448 bits instead of 256, i.e. 1.75x the bits. It is worth the
extra bits when it recovers at least 1.75x as many packets: ratio >= 1.75.

A large ratio alone is not enough: at high p Hamming beats uncoded but still
loses most packets. The figure therefore has three zones:
  * not worth it : ratio < 1.75 (uncoded is good enough)
  * worth it     : ratio >= 1.75 and Hamming still recovers >= MIN_SUCCESS of packets
  * neither works: Hamming recovers < MIN_SUCCESS (a stronger code is needed)
MIN_SUCCESS is a design choice (default 50%: below it, each packet needs more
than 2 transmissions on average). Change it with --min-success.

Reads results.csv (from simulate.py) and saves figure_ratio.png.

Run:
    python ratio_plot.py                     # threshold 50%
    python ratio_plot.py --min-success 0.9   # stricter threshold: 90%
    python ratio_plot.py --k 1024            # longer packets (theory only) -> figure_ratio_k1024.png
"""

import argparse
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


COST = 448 / 256          # 1.75: Hamming sends 1.75x the bits
BLUE, ORANGE = "#257de0", "#f47230"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e5e5e5"
Y_MAX = 1e3               # the ratio keeps rising beyond this; the interesting part is near 1.75


K = 256                   # data bits per packet; changed with --k


def theory_uncoded(p):
    """All K bits must survive: (1 - p)^K."""
    return (1 - p) ** K


def theory_coded(p):
    """Each of the K/4 blocks needs 0 or 1 errors: [(1-p)^7 + 7p(1-p)^6]^(K/4)."""
    return ((1 - p) ** 7 + 7 * p * (1 - p) ** 6) ** (K // 4)


def solve(f, lo=1e-4, hi=1e-1):
    """Bisection on a log scale for the p in (lo, hi) where f changes sign from - to +."""
    for _ in range(100):
        mid = np.sqrt(lo * hi)
        lo, hi = (mid, hi) if f(mid) < 0 else (lo, mid)
    return np.sqrt(lo * hi)


def break_even():
    """The p where P_coded = 1.75 * P_uncoded."""
    return solve(lambda p: theory_coded(p) - COST * theory_uncoded(p))


def hamming_limit(min_success):
    """The p where Hamming's own success rate falls to min_success."""
    return solve(lambda p: min_success - theory_coded(p))


def main():
    parser = argparse.ArgumentParser(description="Ratio figure for the presentation")
    parser.add_argument("--results", default="results.csv")
    parser.add_argument("--out", default=None, help="output file (default figure_ratio.png, or figure_ratio_k<k>.png)")
    parser.add_argument("--k", type=int, default=256,
                        help="data bits per packet (multiple of 4); simulation dots are drawn only for k = 256")
    parser.add_argument("--min-success", type=float, default=0.5,
                        help="lowest acceptable Hamming success rate (fraction), default 0.5")
    args = parser.parse_args()
    global K
    K = args.k
    if args.out is None:
        args.out = "figure_ratio.png" if K == 256 else f"figure_ratio_k{K}.png"

    show_sim = K == 256                      # results.csv was simulated with k = 256
    if show_sim:
        with open(args.results) as f:
            rows = list(csv.DictReader(f))
        p_sim = np.array([float(r["p"]) for r in rows])
        unc_sim = np.array([float(r["uncoded_sim"]) for r in rows])
        cod_sim = np.array([float(r["coded_sim"]) for r in rows])
        keep = unc_sim > 0                   # ratio is undefined where no uncoded packet survived
        ratio_sim = cod_sim[keep] / unc_sim[keep]

    p_line = np.logspace(-4, -1, 600)
    ratio_line = theory_coded(p_line) / theory_uncoded(p_line)
    p_star = break_even()
    p_lim = hamming_limit(args.min_success)
    pct = f"{100 * args.min_success:g}%"

    fig, ax = plt.subplots(figsize=(10, 5.8), dpi=150)

    # Three zones: not worth it | worth it | neither works
    ax.axvspan(1e-4, p_star, color=BLUE, alpha=0.07, lw=0)
    ax.axvspan(p_star, p_lim, color=ORANGE, alpha=0.09, lw=0)
    ax.axvspan(p_lim, 1e-1, color="#9e9e9e", alpha=0.16, lw=0)
    ax.axvline(p_lim, color=TEXT, lw=1, ls=":")

    ax.axhline(COST, color=TEXT, lw=1.2, ls="--")
    # cost-line label sits just below the line, to the right of the break-even point (filled in after p_star)
    ax.axhline(1, color="#bdbdbd", lw=1)

    ax.plot(p_line, np.minimum(ratio_line, Y_MAX * 2), color=ORANGE, lw=2.2, label="Theory")
    if show_sim:
        ax.plot(p_sim[keep], ratio_sim, "o", ms=8, color=ORANGE, mec="white", mew=1.5, label="Simulation")

    ax.axvline(p_star, color=TEXT, lw=1, ls=":")
    ax.text(p_star * 1.15, COST * 0.95, "cost line: Hamming sends 1.75x the bits",
            color=TEXT, fontsize=10, va="top")
    ax.plot([p_star], [COST], "o", ms=9, color=TEXT, mec="white", mew=1.5, zorder=5)
    ax.annotate(f"break-even\np* = {p_star:.1e}", (p_star, COST), xytext=(-115, 38),
                textcoords="offset points", color=TEXT, fontsize=10.5,
                arrowprops=dict(arrowstyle="-", color=TEXT, lw=0.8))

    ax.text(np.sqrt(1e-4 * p_star), 120, "Not worth it\nuncoded is\ngood enough",
            color=BLUE, fontsize=10.5, ha="center", va="center")
    ax.text(np.sqrt(p_star * p_lim), 400, "Worth it\n> 1.75x the packets,\nHamming still works",
            color="#c2520f", fontsize=10.5, ha="center", va="center")
    ax.text(np.sqrt(p_lim * 1e-1), 30, f"Neither works\nHamming recovers\nless than {pct};\nneeds a\nstronger code",
            color="#444444", fontsize=10, ha="center", va="center")
    ax.text(p_lim * 1.08, 3.6, f"Hamming success\n= {pct} at\np = {p_lim:.1e}",
            color=TEXT, fontsize=9.5, ha="left", va="center")

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1e-4, 1e-1)
    ax.set_ylim(0.8, Y_MAX)
    ax.set_yticks([1, 1.75, 10, 100, 1000])
    ax.set_yticklabels(["1x", "1.75x", "10x", "100x", "1000x"])
    ax.set_xlabel("Bit-flip probability p (log scale)", color=TEXT)
    ax.set_ylabel("Packets recovered: Hamming / uncoded", color=TEXT)
    ax.set_title(f"How many times more packets does Hamming(7,4) recover?  (k = {K} bits per packet)", loc="left",
                 color=TEXT, fontsize=13.5, pad=22)
    ax.text(0, 1.02, "ratio = P(recovered, Hamming) / P(recovered, uncoded);  worth the 75% extra bits when ratio > 1.75",
            transform=ax.transAxes, color=TEXT2, fontsize=9.5)

    ax.grid(True, which="major", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=TEXT2)
    ax.legend(loc="upper left", bbox_to_anchor=(0, 0.93), frameon=False, fontsize=9.5)

    fig.tight_layout()
    fig.savefig(args.out, facecolor="white")
    print(f"break-even p* = {p_star:.3e}")
    print(f"Hamming success = {pct} at p = {p_lim:.3e}")
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
