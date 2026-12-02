"""Hamming(7,4) encoder and syndrome decoder 

Codeword bit order (positions 1..7):  p1 p2 d1 p3 d2 d3 d4
All arithmetic is over GF(2): addition = XOR, multiplication = AND.

Every function works on many blocks at once: a block array has shape (n, 4)
for data or (n, 7) for codewords, so a whole packet (or many packets) is
handled with one matrix product instead of a Python loop.
"""

import numpy as np

# Generator matrix G (7x4): codeword x = G @ d (mod 2).
# Row j says which data bits feed codeword bit j.
# D = (d1, d2, d3, d4)
# We use it to construct a 7-bit vector (X) from the 4 original vector data (D).
G = np.array([
    [1, 1, 0, 1],  # p1 = d1 ^ d2 ^ d4
    [1, 0, 1, 1],  # p2 = d1 ^ d3 ^ d4
    [1, 0, 0, 0],  # d1
    [0, 1, 1, 1],  # p3 = d2 ^ d3 ^ d4
    [0, 1, 0, 0],  # d2
    [0, 0, 1, 0],  # d3
    [0, 0, 0, 1],  # d4
], dtype=np.uint8)

# Parity-check matrix H (3x7): syndrome Z = H @ r (mod 2).
# Column j (1-based) is j written in binary, with row 0 as the least significant bit.
# r = X + e_i {i= 1,..,7} 
# We use H as a matrix for linear detections from the vector r (7 bits) to create the vector Z (3 bits).
# Z - elaborate the position of an error if occurs. 
H = np.array([
    [1, 0, 1, 0, 1, 0, 1],
    [0, 1, 1, 0, 0, 1, 1],
    [0, 0, 0, 1, 1, 1, 1],
], dtype=np.uint8)

# Decoding matrix R (4x7): D = R @ x. It picks positions 3, 5, 6, 7.
# The metrics are used only after we correct any correction in the receiver position. 
# Only after corrections can we reconstruct the original 4-bit data (D) from the 7-bit data (X).
R = np.array([
    [0, 0, 1, 0, 0, 0, 0],
    [0, 0, 0, 0, 1, 0, 0],
    [0, 0, 0, 0, 0, 1, 0],
    [0, 0, 0, 0, 0, 0, 1],
], dtype=np.uint8)

# Weights that turn a syndrome (z1, z2, z3) into the error position z1 + 2*z2 + 4*z3.
_SYNDROME_WEIGHTS = np.array([1, 2, 4])


def encode_blocks(data):
    """
    Encode 4-bit blocks. data: shape (n, 4) -> codewords: shape (n, 7).
    With blocks stored as rows, x = G @ d for every row is written d @ G.T.
    """
    data = np.asarray(data, dtype=np.uint8)
    # The model to represent even numbers as 1, and odd numbers as 0. 
    return (data @ G.T) % 2


def syndromes(received):
    """
    Syndrome of each 7-bit block. received: (n, 7) -> (n, 3).
    """
    received = np.asarray(received, dtype=np.uint8)
    # z = H * r
    return (received @ H.T) % 2


def decode_blocks(received):
    """
    Correct up to one bit error per block, then extract the data.
    received: shape (n, 7) -> data estimate: shape (n, 4).
    """
    corrected = np.array(received, dtype=np.uint8, copy=True)
    z = syndromes(corrected)
    position = z @ _SYNDROME_WEIGHTS          # 0 means no error detected, else 1..7
    rows = np.nonzero(position)[0]            # returns the indices of the entries that aren't 0.
    # Flip the bit the syndrome points to, in all erroneous blocks at once (NumPy fancy indexing):
    #   rows                -> the blocks with a nonzero syndrome, e.g. [0, 5]
    #   position[rows] - 1  -> the bit to flip in each of those blocks, as a 0-based column, e.g. [2, 6]
    # The two index arrays are paired element by element, so this flips corrected[0, 2] and
    # corrected[5, 6]. "^= 1" is XOR with 1, which flips a bit (0 -> 1, 1 -> 0).
    # Blocks with syndrome 0 are not in rows, so they are left unchanged.
    corrected[rows, position[rows] - 1] ^= 1
    return (corrected @ R.T) % 2


def encode_packet(bits):
    """
    Encode a flat bit array whose length is a multiple of 4 (256 -> 448).
    """
    # If a 256-bit vector enters, it's transformed to a matrix of 4x64 
    # and then reshaped using the encoded blocks to 7x64 - (total of 448 bits)
    bits = np.asarray(bits, dtype=np.uint8)
    return encode_blocks(bits.reshape(-1, 4)).reshape(-1)


def decode_packet(bits):
    """Decode a flat bit array whose length is a multiple of 7 (448 -> 256)."""
    bits = np.asarray(bits, dtype=np.uint8)
    return decode_blocks(bits.reshape(-1, 7)).reshape(-1)
