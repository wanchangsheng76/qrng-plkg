"""
Cascade Information Reconciliation Protocol (§4.4, Lemma 2)

Implements the Cascade protocol for correcting discrepancies between
Alice's and Bob's raw key bits.
"""

import numpy as np
import config as cfg


def cascade_reconcile(alice_bits: np.ndarray,
                      bob_bits: np.ndarray,
                      R: int = cfg.R,
                      kdr_0: float = cfg.KDR_0) -> tuple[np.ndarray, int]:
    """
    Cascade reconciliation protocol.

    Args:
        alice_bits: Alice's raw key bits (1D bool array)
        bob_bits: Bob's raw key bits (1D bool array)
        R: Number of Cascade rounds
        kdr_0: Initial Key Disagreement Rate

    Returns:
        (reconciled_bits, leaked_bits) — reconciled key + total parity bits leaked
    """
    n = min(len(alice_bits), len(bob_bits))
    alice = alice_bits[:n].copy()
    bob   = bob_bits[:n].copy()
    leaked = 0

    for r in range(R):
        # Block size: aim for ~1 expected error per block
        target_block = max(2, int(1.0 / max(kdr_0, 0.001)))
        block_size = max(2, min(target_block, n // (R - r + 1)))
        block_size = min(block_size, n // 2)
        
        if r > 0:
            kdr_now = np.mean(alice != bob)
            kdr_now = max(kdr_now, 0.001)
            target_block = max(2, int(1.0 / kdr_now))
            block_size = max(2, target_block // (2 ** (r - 1)))

        indices = np.arange(n)
        np.random.shuffle(indices)

        for start in range(0, n, block_size):
            end = min(start + block_size, n)
            block = indices[start:end]
            if len(block) < 2:
                continue

            # Compute parity
            parity_a = np.bitwise_xor.reduce(alice[block].astype(int))
            parity_b = np.bitwise_xor.reduce(bob[block].astype(int))
            leaked += 1  # Public parity bit

            if parity_a != parity_b:
                # Binary search for error position
                lo, hi = 0, len(block) - 1
                while lo < hi:
                    mid = (lo + hi) // 2
                    sub_block = block[lo:mid + 1]
                    sub_parity_a = np.bitwise_xor.reduce(alice[sub_block].astype(int))
                    sub_parity_b = np.bitwise_xor.reduce(bob[sub_block].astype(int))
                    leaked += 1
                    if sub_parity_a != sub_parity_b:
                        hi = mid
                    else:
                        lo = mid + 1
                # Correct the error at position lo
                bob[block[lo]] = alice[block[lo]]

    return bob, leaked


def compute_kdr(alice: np.ndarray, bob: np.ndarray) -> float:
    """Compute Key Disagreement Rate between Alice and Bob."""
    return np.mean(alice != bob)
