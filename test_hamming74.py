"""Task 1 verification: all 16 data words, with no error and with every single-bit error.

Run either way:
    python test_hamming74.py     (prints a full table)
    pytest                       (runs the same checks as tests)
"""

import itertools

import numpy as np

from hamming74 import G, H, R, decode_blocks, decode_packet, encode_blocks, encode_packet, syndromes

ALL_DATA = np.array(list(itertools.product([0, 1], repeat=4)), dtype=np.uint8)  # 16 x 4


def test_matrix_identities():
    """H @ G = 0 (every codeword passes all checks) and R @ G = I (decoding undoes encoding)."""
    assert not ((H @ G) % 2).any()
    assert np.array_equal((R @ G) % 2, np.eye(4, dtype=np.uint8))


def test_no_error():
    codewords = encode_blocks(ALL_DATA)
    assert not syndromes(codewords).any()
    assert np.array_equal(decode_blocks(codewords), ALL_DATA)


def test_every_single_bit_error():
    codewords = encode_blocks(ALL_DATA)
    for i in range(7):
        received = codewords.copy()
        received[:, i] ^= 1
        position = syndromes(received) @ np.array([1, 2, 4])
        assert np.all(position == i + 1), f"syndrome does not point to bit {i + 1}"
        assert np.array_equal(decode_blocks(received), ALL_DATA), f"error at bit {i + 1} not corrected"


def test_packet_round_trip():
    rng = np.random.default_rng(0)
    bits = rng.integers(0, 2, 256, dtype=np.uint8)
    sent = encode_packet(bits)
    assert sent.size == 448
    assert np.array_equal(decode_packet(sent), bits)


def _fmt(bits):
    return "".join(str(b) for b in bits)


def main():
    test_matrix_identities()
    print("H*G = 0 and R*G = I4 (mod 2): OK\n")

    codewords = encode_blocks(ALL_DATA)
    header = "data  codeword  no err  " + "  ".join(f"e{i}" for i in range(1, 8))
    print(header)
    print("-" * len(header))
    passed = 0
    for d, x in zip(ALL_DATA, codewords):
        cases = [x.copy()]
        for i in range(7):
            r = x.copy()
            r[i] ^= 1
            cases.append(r)
        ok = [np.array_equal(decode_blocks(r[None, :])[0], d) for r in cases]
        passed += sum(ok)
        marks = ["ok" if o else "FAIL" for o in ok]
        print(f"{_fmt(d)}  {_fmt(x)}   {marks[0]:>4}   " + "  ".join(f"{m:>2}" for m in marks[1:]))

    total = len(ALL_DATA) * 8
    print(f"\n{passed}/{total} cases decoded correctly")
    test_packet_round_trip()
    print("256-bit packet -> 448 bits -> 256 bits round trip: OK")


if __name__ == "__main__":
    main()
