"""Task 2: send random packets through a binary symmetric channel, with and without Hamming(7,4).

For each crossover probability p (15 values, log-spaced from 1e-4 to 1e-1):
  * uncoded: send the 256 raw data bits
  * coded:   encode into 64 Hamming(7,4) codewords (448 bits), send, decode
  * bonus:   encode into 24 Hamming(15,11) codewords (360 bits), send, decode
A packet is "recovered" only if all 256 decoded data bits equal the sent bits.

Results are saved to results.csv (used by the plotting script in Task 3).

Run:
    python simulate.py                       # defaults: N = 10,000 packets, seed 1
    python simulate.py --packets 2000 --seed 7
"""

import argparse
import csv

import numpy as np

from hamming74 import decode_blocks, encode_blocks
import hamming15_11

K = 256                      # data bits per packet
BLOCKS = K // 4              # 64 Hamming blocks per packet
N_SENT_CODED = BLOCKS * 7    # 448 transmitted bits per coded packet

# Bonus, Hamming(15,11): 256 is not a multiple of 11, so the packet is padded with
# 8 zero bits to 264 = 24 x 11 data bits, giving 24 x 15 = 360 transmitted bits.
BLOCKS_15 = -(-K // 11)              # 24 blocks (rounded up)
PAD_15 = BLOCKS_15 * 11 - K          # 8 padding bits
N_SENT_15 = BLOCKS_15 * 15           # 360 transmitted bits


def bsc(bits, p, rng):
    """Binary symmetric channel: flip every bit independently with probability p.

    rng.random draws an independent uniform number in [0, 1) for every bit;
    the bit is flipped exactly when its number is below p, which happens with
    probability p. XOR with the flip mask (1 = flip) applies the errors.
    """
    flips = (rng.random(bits.shape) < p).astype(np.uint8)
    return bits ^ flips


def simulate_uncoded(p, n_packets, rng):
    """Fraction of packets whose 256 raw bits all survive the channel."""
    data = rng.integers(0, 2, size=(n_packets, K), dtype=np.uint8)
    received = bsc(data, p, rng)
    recovered = np.all(received == data, axis=1)   # one True/False per packet
    return recovered.mean()


def simulate_coded(p, n_packets, rng):
    """Fraction of packets whose 256 data bits are all correct after Hamming decoding."""
    data = rng.integers(0, 2, size=(n_packets, K), dtype=np.uint8)

    # All packets at once: (N, 256) -> (N*64, 4) blocks -> (N*64, 7) codewords -> (N, 448) bits
    codewords = encode_blocks(data.reshape(-1, 4))
    sent = codewords.reshape(n_packets, N_SENT_CODED)

    received = bsc(sent, p, rng)

    # (N, 448) -> (N*64, 7) -> decode -> (N*64, 4) -> (N, 256)
    decoded = decode_blocks(received.reshape(-1, 7)).reshape(n_packets, K)
    recovered = np.all(decoded == data, axis=1)
    return recovered.mean()


def simulate_coded_15_11(p, n_packets, rng):
    """Bonus: fraction of packets recovered with Hamming(15,11)."""
    data = rng.integers(0, 2, size=(n_packets, K), dtype=np.uint8)
    padded = np.concatenate([data, np.zeros((n_packets, PAD_15), dtype=np.uint8)], axis=1)  # (N, 264)

    sent = hamming15_11.encode_blocks(padded.reshape(-1, 11)).reshape(n_packets, N_SENT_15)
    received = bsc(sent, p, rng)

    decoded = hamming15_11.decode_blocks(received.reshape(-1, 15)).reshape(n_packets, BLOCKS_15 * 11)
    recovered = np.all(decoded[:, :K] == data, axis=1)   # only the 256 real data bits count
    return recovered.mean()


def theory_uncoded(p):
    """All 256 bits must survive: P = (1 - p)^256."""
    return (1 - p) ** K


def theory_coded(p):
    """Each block survives with 0 or 1 errors; the 64 blocks are independent.

    P = [(1 - p)^7 + 7 p (1 - p)^6]^64. This is exact for Hamming(7,4),
    because it is a perfect code: 2 or more errors in a block always give wrong data.
    """
    block_ok = (1 - p) ** 7 + 7 * p * (1 - p) ** 6
    return block_ok ** BLOCKS


def theory_coded_15_11(p):
    """Bonus: P = [(1 - p)^15 + 15 p (1 - p)^14]^24.

    Treats all 24 blocks as data. The last block holds only 3 real data bits
    (plus 8 padding bits), so this is very slightly pessimistic: some double
    errors there damage only padding. The difference is under half a
    percentage point everywhere on the figure.
    """
    block_ok = (1 - p) ** 15 + 15 * p * (1 - p) ** 14
    return block_ok ** BLOCKS_15


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--packets", type=int, default=10_000, help="packets per p value (N)")
    parser.add_argument("--seed", type=int, default=1, help="random seed, for reproducible results")
    parser.add_argument("--out", default="results.csv", help="output CSV file")
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    rng_15 = np.random.default_rng(args.seed + 1)   # separate stream: Hamming(7,4) results stay unchanged
    p_values = np.logspace(-4, -1, 15)   # 15 values, evenly spaced on a log scale

    rows = []
    print(f"N = {args.packets} packets per p, seed = {args.seed}\n")
    print(f"{'p':>10} {'uncoded sim':>12} {'uncoded th':>11} {'coded sim':>10} {'coded th':>9}"
          f" {'(15,11) sim':>12} {'(15,11) th':>11}")
    for p in p_values:
        unc = simulate_uncoded(p, args.packets, rng)
        cod = simulate_coded(p, args.packets, rng)
        c15 = simulate_coded_15_11(p, args.packets, rng_15)
        unc_th, cod_th, c15_th = theory_uncoded(p), theory_coded(p), theory_coded_15_11(p)
        rows.append([p, unc, unc_th, cod, cod_th, c15, c15_th])
        print(f"{p:10.2e} {100 * unc:11.2f}% {100 * unc_th:10.2f}% {100 * cod:9.2f}% {100 * cod_th:8.2f}%"
              f" {100 * c15:11.2f}% {100 * c15_th:10.2f}%")

    with open(args.out, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["p", "uncoded_sim", "uncoded_theory", "coded_sim", "coded_theory",
                         "coded15_sim", "coded15_theory"])
        # Readable precision: N = 10,000 makes simulated fractions exact to 4 decimals;
        # theory keeps 6 significant digits so tiny values (e.g. 1.9e-12) stay visible.
        for p, unc, unc_th, cod, cod_th, c15, c15_th in rows:
            writer.writerow([f"{p:.4e}", f"{unc:.4f}", f"{unc_th:.6g}", f"{cod:.4f}", f"{cod_th:.6g}",
                             f"{c15:.4f}", f"{c15_th:.6g}"])
    print(f"\nSaved {args.out} (fractions, not percentages)")


if __name__ == "__main__":
    main()
