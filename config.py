"""
Simulation Configuration — QRNG-CWC PLKG System
All parameters aligned with main.tex §2 (System Model) and §6 (Performance Evaluation).
"""

import numpy as np

# ── System parameters (§2.1) ──────────────────────────────────────────────
N_sensors = 100             # Total sensors in IIoT deployment
B          = 20e6           # Bandwidth [Hz] (802.11n HT20)
N_sc       = 56             # Active subcarriers (64 total, 4 pilots, 4 null, DC removed)
tau        = 50e-3          # Probing period [s] (§2.1 Table)
T_coh      = 30.0           # Coherence time [s] (>30s per §2.1 Table)
f_c        = 2.412e9        # Carrier frequency [Hz] (WiFi Ch 1)

# ── Antenna configuration (§2.2) ──────────────────────────────────────────
N          = 4              # Antenna elements (ULA)
M_eff      = 7              # Effective frequency diversity groups
d          = 1.0 / (2 * 2.412e9) * 3e8  # λ/2 spacing ≈ 6.25cm

# ── QRNG parameters (§6.1) ────────────────────────────────────────────────
QRNG_FILE  = "../量子随机数发生器的随机数QRNG.dat"
h_Q        = 0.95           # Min-entropy per bit
q_DAC      = 12             # DAC bits per phase dimension

# ── Channel model (§6.1, TGn indoor) ──────────────────────────────────────
L          = 12             # Multipath components
tau_rms    = 75e-9          # RMS delay spread [s]
SNR_B_dB   = 20             # Bob SNR [dB]
SNR_E_dB   = 10             # Eve SNR [dB]

# ── CSI processing (§6.2) ─────────────────────────────────────────────────
QUANT_BITS = 4              # Adaptive quantization bits/dimension
FILTER_WIN = 10             # Moving average window (E0 baseline)
CSI_ROUNDS = 50_000         # Probing rounds for main experiment

# ── Prediction attack (§6.2) ──────────────────────────────────────────────
TRAIN_ROUNDS = 10_000
TEST_ROUNDS  =  5_000
LSTM_HIDDEN  = 64
LSTM_LAYERS  = 2
TRANSFORMER_HEADS = 4
TRANSFORMER_LAYERS = 2

# ── Cascade reconciliation (§4.4, Lemma 2) ────────────────────────────────
R           = 4             # Cascade rounds
KDR_0       = 0.05          # Initial key disagreement rate

# ── Lyapunov scheduling (§5, §6.3) ────────────────────────────────────────
V_VALUES    = [1, 10, 100, 1000, 10000]
N_MAX       = N             # Max simultaneously served sensors (=N antennas)

# ── NIST tests (§6.3) ─────────────────────────────────────────────────────
NIST_BITS   = 1_000_000     # Key sample size for NIST testing
NIST_EXE    = "C:/temp/nist_sts/assess.exe"

# ── PRNG configurations (§6.2 matrix) ─────────────────────────────────────
PRNG_8BIT_LCG    = 8        # E1: 8-bit LCG (256 states, period 256, gradient-learnable)
PRNG_16BIT_MT    = 16       # E2: 16-bit MT seed (65536 states, MLE-breakable)

# ── Derived quantities ────────────────────────────────────────────────────
SNR_B_lin  = 10 ** (SNR_B_dB / 10)
SNR_E_lin  = 10 ** (SNR_E_dB / 10)
sigma_B2   = 1.0 / SNR_B_lin  # Normalized noise variance (signal power = 1)
sigma_E2   = 1.0 / SNR_E_lin
CS_QRNG    = max(0, np.log2(1+SNR_B_lin) - np.log2(1+SNR_E_lin/(N*M_eff)))  # §3.3
B_probe    = B * 0.01        # Probing bandwidth (η_probe = 1%)
delta_f    = B / 64           # Subcarrier spacing ≈ 312.5 kHz
subcarrier_indices = np.arange(-28, 29)  # 802.11n subcarrier indices
subcarrier_indices = subcarrier_indices[subcarrier_indices != 0]  # remove DC


def grouping_function(k: int, M_eff: int = M_eff, N_sc: int = N_sc) -> int:
    """Subcarrier-to-group mapping (§2.2, Eq. 10)."""
    return int(np.floor(k * M_eff / N_sc))


def generate_prng_lcg(seed: int, n_samples: int, bits: int = 8) -> np.ndarray:
    """
    Simple LCG PRNG: x_{n+1} = (a * x_n + c) mod 2^bits.
    Period = 2^bits. Used for E1 (8-bit, 256 states, gradient-learnable).
    """
    a = np.uint32(1664525)
    c = np.uint32(1013904223)
    mask = np.uint32((1 << bits) - 1)
    state = np.uint32(seed) & mask
    out = np.zeros(n_samples, dtype=np.float64)
    for i in range(n_samples):
        state = (a * state + c) & mask
        out[i] = float(state) / float(2 ** bits)
    return out


def generate_prng_mt(seed: int, n_samples: int, seed_bits: int = 256) -> np.ndarray:
    """
    Mersenne Twister PRNG (MT19937 via numpy RandomState).
    For E2: 16-bit seed → 65536 possible MT states.
    MT is gradient-resistant but information-theoretically breakable (MLE, Fig.8).
    """
    seed_int = int(seed)
    if seed_bits <= 32:
        rng = np.random.RandomState(seed_int % (2 ** seed_bits))
        return rng.rand(n_samples)
    else:
        import random
        hashed = hash((seed_int, seed_bits)) % (2 ** 32)
        random.seed(hashed)
        return np.array([random.random() for _ in range(n_samples)])

# backward compatibility alias
generate_prng = generate_prng_mt
