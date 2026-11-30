"""Hamming(15,11) encoder and syndrome decoder (bonus).

The same idea as Hamming(7,4), one size bigger:
  * 15-bit codeword, positions 1..15
  * parity bits at the powers of two: positions 1, 2, 4, 8  (p1 p2 p3 p4)
  * data bits at the other 11 positions: 3, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15
  * column j of H is j written in binary, so for a single error the syndrome
    reads directly as the position of the flipped bit (0 = no error)

The functions have the same names and shapes as in hamming74.py:
data (n, 11) <-> codewords (n, 15).
"""

import numpy as np

N, K, R_BITS = 15, 11, 4                        # codeword length, data bits, parity bits
POSITIONS = np.arange(1, N + 1)                 # 1..15
PARITY_POS = np.array([1, 2, 4, 8])             # powers of two
DATA_POS = np.array([j for j in POSITIONS if j not in PARITY_POS])   # 3, 5, 6, 7, 9, ..., 15

# Parity-check matrix H (4x15): row i has a 1 wherever bit i of the position number is 1,
# so column j is j in binary (row 0 = least significant bit).
H = np.array([[(j >> i) & 1 for j in POSITIONS] for i in range(R_BITS)], dtype=np.uint8)

# Decoding matrix R (11x15): picks the data positions out of a corrected codeword.
R = np.zeros((K, N), dtype=np.uint8)
R[np.arange(K), DATA_POS - 1] = 1

# Generator matrix G (15x11): codeword X = G @ D (mod 2).
# A data bit is copied to its own position, and parity bit p_i (at position 2^i)
# is the XOR of every data bit whose position has bit i set. That makes every
# parity check (every row of H) see an even number of 1s, so H @ G = 0.
G = np.zeros((N, K), dtype=np.uint8)
G[DATA_POS - 1, np.arange(K)] = 1
for i, pos in enumerate(PARITY_POS):
    G[pos - 1] = H[i, DATA_POS - 1]

_SYNDROME_WEIGHTS = np.array([1, 2, 4, 8])      # syndrome (z1, z2, z3, z4) -> z1 + 2 z2 + 4 z3 + 8 z4


def encode_blocks(data):
    """Encode 11-bit blocks. data: shape (n, 11) -> codewords: shape (n, 15)."""
    data = np.asarray(data, dtype=np.uint8)
    return (data @ G.T) % 2


def syndromes(received):
    """Syndrome of each 15-bit block. received: (n, 15) -> (n, 4)."""
    received = np.asarray(received, dtype=np.uint8)
    return (received @ H.T) % 2


def decode_blocks(received):
    """Correct up to one bit error per block, then extract the data.

    received: shape (n, 15) -> data estimate: shape (n, 11).
    """
    corrected = np.array(received, dtype=np.uint8, copy=True)
    position = syndromes(corrected) @ _SYNDROME_WEIGHTS   # 0 = no error, else 1..15
    rows = np.nonzero(position)[0]
    corrected[rows, position[rows] - 1] ^= 1
    return (corrected @ R.T) % 2
