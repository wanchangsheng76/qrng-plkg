"""
Toeplitz Hashing — Privacy Amplification (§4.1, Lemma 1)

Uses Toeplitz matrix multiplication (universal₂ hash family) to
compress the reconciled key and eliminate information leakage.
"""

import numpy as np


def toeplitz_privacy_amplify(key_bits: np.ndarray,
                              final_length: int,
                              security_param: int = 80) -> np.ndarray:
    """
    Privacy amplification via Toeplitz hashing.

    Args:
        key_bits: Reconciled key bits (1D bool array, length = n)
        final_length: Desired output key length m = n - leaked - s
        security_param: Security parameter s (bits), default 80

    Returns:
        Final key bits of length final_length
    """
    n = len(key_bits)
    if final_length >= n:
        return key_bits[:final_length]

    m = final_length
    key_int = key_bits.astype(np.uint8)

    # Toeplitz matrix: row i is shifted (n-m+1) random bits
    # We use a simple random seed-based approach
    rng = np.random.RandomState(hash(tuple(key_int[:100])) % (2**31))
    toeplitz_seed = rng.randint(0, 2, size=n + m - 1, dtype=np.uint8)

    output = np.zeros(m, dtype=np.uint8)
    for i in range(m):
        # Toeplitz row i: toeplitz_seed[m-1-i : n+m-1-i]
        row = toeplitz_seed[m - 1 - i: n + m - 1 - i]
        output[i] = np.bitwise_xor.reduce(row & key_int) % 2

    return output.astype(bool)
