"""
QRNG Data Loader
Loads real quantum random numbers from ID Quantique Quantis QRNG.dat.
File format: raw binary bytes (U[0,255]), 125 MB.
"""

import numpy as np
import config as cfg


class QRNGBuffer:
    """Manages the QRNG byte stream with circular buffering."""

    def __init__(self, filepath: str = cfg.QRNG_FILE):
        self.bytes = np.fromfile(filepath, dtype=np.uint8)
        self.total_bytes = len(self.bytes)
        self.ptr = 0
        print(f"[QRNG] Loaded {self.total_bytes / 1e6:.1f} MB"
              f" ({self.total_bytes * 8 / 1e6:.1f} Mbit) from {filepath}")
        # Verify uniformity quickly
        sample = self.bytes[:100000]
        print(f"[QRNG] Quick check: mean={sample.mean():.1f}"
              f" (expected ~127.5), std={sample.std():.1f}"
              f" (expected ~73.9)")

    def get_bytes(self, n: int) -> np.ndarray:
        """Get the next n bytes, wrapping around if needed."""
        if self.ptr + n <= self.total_bytes:
            chunk = self.bytes[self.ptr:self.ptr + n]
            self.ptr += n
        else:
            first = self.bytes[self.ptr:]
            remaining = n - len(first)
            second = self.bytes[:remaining]
            chunk = np.concatenate([first, second])
            self.ptr = remaining
        return chunk

    def get_phases(self, n_dims: int, q: int = cfg.q_DAC) -> np.ndarray:
        """
        Generate n_dims phase values φ ∈ [0, 2π) using q-bit DAC precision.
        Each q-bit sample = 2 consecutive bytes concatenated → [0, 2^q) → [0, 2π).
        """
        bytes_needed = 2 * n_dims  # 2 bytes per q-bit phase sample
        raw = self.get_bytes(bytes_needed).astype(np.uint16)
        raw_pairs = (raw[0::2].astype(np.uint32) << 8) | raw[1::2]
        # Mask to q bits
        raw_pairs = raw_pairs & ((1 << q) - 1)
        return raw_pairs.astype(np.float64) * (2 * np.pi) / (1 << q)


# Global singleton
_qrng: QRNGBuffer | None = None


def get_qrng() -> QRNGBuffer:
    """Get or create the global QRNG buffer."""
    global _qrng
    if _qrng is None:
        _qrng = QRNGBuffer()
    return _qrng


def reset_qrng():
    """Reset the QRNG buffer pointer."""
    global _qrng
    _qrng = None
