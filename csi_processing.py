"""
CSI Post-Processing: Filtering, Quantization, Key Extraction
"""

import numpy as np
import config as cfg


def amplitude_filter(amplitudes: np.ndarray, win: int = cfg.FILTER_WIN) -> np.ndarray:
    """Moving average filter for CSI amplitude."""
    if win <= 1:
        return amplitudes
    kernel = np.ones(win) / win
    filtered = np.apply_along_axis(
        lambda x: np.convolve(x, kernel, mode='valid'), -1, amplitudes
    )
    return filtered


def phase_extraction(H_eff: np.ndarray) -> np.ndarray:
    """Extract phase from complex CSI measurements."""
    return np.angle(H_eff)


def amplitude_extraction(H_eff: np.ndarray) -> np.ndarray:
    """Extract amplitude from complex CSI measurements."""
    return np.abs(H_eff)


def multi_bit_quantize(data: np.ndarray, bits: int = cfg.QUANT_BITS,
                       guard_band: float = 0.02) -> np.ndarray:
    """
    Multi-bit adaptive quantization with guard band.

    Args:
        data: Real-valued CSI features (amplitude or phase)
        bits: Number of quantization bits (1-4)
        guard_band: Fraction of samples near boundaries to discard

    Returns:
        Quantized integer values in [0, 2^bits - 1], with NaN at guard band
    """
    if bits < 1:
        return np.array([])

    levels = 2 ** bits
    # Adaptive thresholds based on CDF
    sorted_data = np.sort(data.flatten())
    # Drop guard band at boundaries
    n_total = len(sorted_data)
    lo = int(n_total * guard_band / 2)
    hi = int(n_total * (1 - guard_band / 2))
    if hi <= lo:
        return np.zeros_like(data, dtype=int)

    valid = sorted_data[lo:hi]
    thresholds = np.percentile(valid, np.linspace(0, 100, levels + 1)[1:-1])

    # Quantize
    quantized = np.digitize(data, thresholds)
    quantized = np.clip(quantized, 0, levels - 1)

    # Mark guard band samples as -1 (outlier sentinel)
    quantized = quantized.astype(int)
    quantized[data < sorted_data[lo]] = -1
    quantized[data > sorted_data[hi]] = -1

    return quantized


def extract_key_bits(H_eff: np.ndarray,
                     use_amplitude: bool = True,
                     use_phase: bool = True,
                     bits: int = cfg.QUANT_BITS) -> np.ndarray:
    """
    Extract raw key bits from CSI measurements.

    Returns boolean array of key bits.
    """
    bits_list = []

    if use_amplitude:
        amp = amplitude_extraction(H_eff)
        q_amp = multi_bit_quantize(amp, bits)
        valid_mask = q_amp >= 0  # Skip guard band (-1)
        for b in range(bits):
            bits_list.append(((q_amp[valid_mask] >> b) & 1).flatten())

    if use_phase:
        if bits == 1 and not use_amplitude:
            # For 1-bit phase-only: use fixed threshold at 0 to avoid
            # bias from adaptive percentile-based quantization.
            # phase ∈ [0,π) → 1, phase ∈ [-π,0) → 0
            ph = phase_extraction(H_eff)
            ph_bits = (ph >= 0).astype(int).flatten()
            bits_list.append(ph_bits)
        else:
            ph = phase_extraction(H_eff)
            q_ph = multi_bit_quantize(ph, bits)
            valid_mask = q_ph >= 0
            for b in range(bits):
                bits_list.append(((q_ph[valid_mask] >> b) & 1).flatten())

    if not bits_list:
        return np.array([], dtype=bool)

    return np.concatenate(bits_list).astype(bool)


def compute_min_entropy(data: np.ndarray, normalized: bool = True) -> float:
    """
    Estimate min-entropy from CSI measurement data.
    Uses the Most Common Value (MCV) estimator approach.

    Args:
        data: Raw CSI measurements (complex or real)
        normalized: If True, return bits per dimension
    """
    if np.iscomplexobj(data):
        data = np.concatenate([data.real.flatten(), data.imag.flatten()])
    else:
        data = data.flatten()

    # Discretize into 256 bins
    bins = np.linspace(data.min(), data.max(), 257)
    hist, _ = np.histogram(data, bins=bins)
    if hist.sum() == 0:
        return 0.0

    p_max = hist.max() / hist.sum()
    h_min = -np.log2(p_max) if p_max > 0 else 0.0

    if normalized:
        return h_min
    return h_min * len(data)
