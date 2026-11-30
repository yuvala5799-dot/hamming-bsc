"""Bonus verification: Hamming(15,11) on all 2048 data words, with no error and every single-bit error.

Run either way:
    python test_hamming15_11.py
    pytest
"""

import itertools

import numpy as np

from hamming15_11 import G, H, R, decode_blocks, encode_blocks, syndromes

ALL_DATA = np.array(list(itertools.product([0, 1], repeat=11)), dtype=np.uint8)  # 2048 x 11


def test_matrix_identities():
    """H @ G = 0 and R @ G = I11 (mod 2)."""
    assert not ((H @ G) % 2).any()
    assert np.array_equal((R @ G) % 2, np.eye(11, dtype=np.uint8))


def test_columns_of_H_are_binary_positions():
    assert np.array_equal(np.array([1, 2, 4, 8]) @ H, np.arange(1, 16))


def test_no_error():
    codewords = encode_blocks(ALL_DATA)
    assert not syndromes(codewords).any()
    assert np.array_equal(decode_blocks(codewords), ALL_DATA)


def test_every_single_bit_error():
    codewords = encode_blocks(ALL_DATA)
    for i in range(15):
        received = codewords.copy()
        received[:, i] ^= 1
        position = syndromes(received) @ np.array([1, 2, 4, 8])
        assert np.all(position == i + 1)
        assert np.array_equal(decode_blocks(received), ALL_DATA)


def main():
    test_matrix_identities()
    test_columns_of_H_are_binary_positions()
    print("H*G = 0, R*G = I11, columns of H = 1..15 in binary: OK")
    test_no_error()
    test_every_single_bit_error()
    print(f"{len(ALL_DATA)} data words x (no error + 15 single-bit errors) = {len(ALL_DATA) * 16} cases: all decoded correctly")


if __name__ == "__main__":
    main()
