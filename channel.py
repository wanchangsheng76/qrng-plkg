"""
TGn Indoor Multipath Channel Simulator
Implements the 802.11n TGn channel model for static IIoT environments.
Generates synthetic CSI matrices H_AB(k) and H_AE(k) for all subcarriers.
"""

import numpy as np
import config as cfg
from qrng_loader import get_qrng


class ChannelSimulator:
    """
    Static multipath channel with QRNG-driven phase perturbation.

    Physical channel:
        H_AB(k) = Σ_ℓ α_ℓ · exp(-j2π f_k τ_ℓ)   (deterministic, static)

    Effective channel (Bob):
        H_eff^(n)(k) = H_AB^(n)(k) · e^{jψ_n} · e^{jφ_g(k)} + W_B

    Effective channel (Eve):
        H_eff^(E)(k) = Σ_n H_AE^(n)(k) · e^{jψ_n} · e^{jφ_g(k)} · e^{-j2π d_n sin(θ_E)/λ} + W_E
    """

    def __init__(self, seed: int = 42):
        self.rng = np.random.RandomState(seed)
        self._init_channel()

    def _init_channel(self):
        """Generate static multipath channel for the entire simulation."""
        # Path gains (complex, Rayleigh fading on first call, then frozen)
        alpha_B = (self.rng.randn(cfg.L, cfg.N, cfg.N_sc)
                   + 1j * self.rng.randn(cfg.L, cfg.N, cfg.N_sc)) / np.sqrt(2 * cfg.L)
        alpha_E = (self.rng.randn(cfg.L, cfg.N, cfg.N_sc)
                   + 1j * self.rng.randn(cfg.L, cfg.N, cfg.N_sc)) / np.sqrt(2 * cfg.L)

        # Path delays (uniformly spaced within τ_rms window)
        tau = np.sort(cfg.tau_rms * self.rng.rand(cfg.L))

        # Frequency-domain channel matrix: H_AB of shape (N, N_sc)
        self.H_AB = np.zeros((cfg.N, cfg.N_sc), dtype=complex)
        self.H_AE = np.zeros((cfg.N, cfg.N_sc), dtype=complex)

        f_k = cfg.f_c + cfg.subcarrier_indices * cfg.delta_f
        for ell in range(cfg.L):
            phase = -2j * np.pi * f_k * tau[ell]
            self.H_AB += alpha_B[ell] * np.exp(phase)[np.newaxis, :]
            self.H_AE += alpha_E[ell] * np.exp(phase)[np.newaxis, :]

        # Eve angle (random, fixed)
        self.theta_E = self.rng.uniform(-np.pi / 4, np.pi / 4)

    def probing_round(self,
                      is_qrng: bool = True,
                      prng_seed: int | None = None,
                      prng_bits: int = 256) -> dict:
        """
        Execute one probing round.

        Args:
            is_qrng: Use QRNG (True) or PRNG (False)
            prng_seed: PRNG seed for PRNG mode
            prng_bits: PRNG seed bit length

        Returns:
            dict with Bob's and Eve's CSI measurements
        """
        # ── Generate phases ────────────────────────────────────────────────
        n_phases = cfg.N + cfg.M_eff  # spatial + frequency

        if is_qrng:
            qrng = get_qrng()
            phases = qrng.get_phases(n_phases)
        else:
            from config import generate_prng
            phases_uniform = generate_prng(prng_seed or 0, n_phases, prng_bits)
            phases = phases_uniform * 2 * np.pi

        psi_n  = phases[:cfg.N]        # per-antenna spatial phases
        phi_g  = phases[cfg.N:]        # per-subcarrier-group frequency phases

        # ── Build effective channel ────────────────────────────────────────
        H_eff_B = np.zeros((cfg.N, cfg.N_sc), dtype=complex)
        H_eff_E = np.zeros(cfg.N_sc, dtype=complex)

        for n in range(cfg.N):
            for k in range(cfg.N_sc):
                g = cfg.grouping_function(k)
                # Bob: per-antenna observation (Alice transmits sequentially)
                H_eff_B[n, k] = (self.H_AB[n, k]
                                 * np.exp(1j * psi_n[n])
                                 * np.exp(1j * phi_g[g]))
                # Eve: superposition of all antenna signals (single antenna)
                geo_phase = np.exp(-1j * 2 * np.pi * n * cfg.d
                                   * np.sin(self.theta_E) * cfg.f_c / 3e8)
                H_eff_E[k] += (self.H_AE[n, k]
                               * np.exp(1j * psi_n[n])
                               * np.exp(1j * phi_g[g])
                               * geo_phase)

        # ── Add noise ──────────────────────────────────────────────────────
        noise_B = (np.sqrt(cfg.sigma_B2 / 2)
                   * (self.rng.randn(cfg.N, cfg.N_sc)
                      + 1j * self.rng.randn(cfg.N, cfg.N_sc)))
        noise_E = (np.sqrt(cfg.sigma_E2 / 2)
                   * (self.rng.randn(cfg.N_sc)
                      + 1j * self.rng.randn(cfg.N_sc)))

        H_eff_B += noise_B
        H_eff_E += noise_E

        return {
            'H_eff_B': H_eff_B,       # (N, N_sc) — per-antenna Bob CSI
            'H_eff_E': H_eff_E,       # (N_sc,)   — Eve CSI
            'phases': phases,         # (N+M_eff,) — QRNG/PRNG phases
            'psi_n': psi_n,           # (N,)       — spatial phases
            'phi_g': phi_g,           # (M_eff,)   — frequency phases
        }

    def probing_round_static(self) -> dict:
        """One probing round WITHOUT any phase perturbation (E0 baseline)."""
        # Fixed phases (all zeros)
        psi_n = np.zeros(cfg.N)
        phi_g = np.zeros(cfg.M_eff)

        H_eff_B = np.zeros((cfg.N, cfg.N_sc), dtype=complex)
        for n in range(cfg.N):
            for k in range(cfg.N_sc):
                H_eff_B[n, k] = self.H_AB[n, k]

        H_eff_E = np.zeros(cfg.N_sc, dtype=complex)
        for n in range(cfg.N):
            for k in range(cfg.N_sc):
                geo_phase = np.exp(-1j * 2 * np.pi * n * cfg.d
                                   * np.sin(self.theta_E) * cfg.f_c / 3e8)
                H_eff_E[k] += self.H_AE[n, k] * geo_phase

        # Add noise (same noise model)
        noise_B = (np.sqrt(cfg.sigma_B2 / 2)
                   * (self.rng.randn(cfg.N, cfg.N_sc)
                      + 1j * self.rng.randn(cfg.N, cfg.N_sc)))
        noise_E = (np.sqrt(cfg.sigma_E2 / 2)
                   * (self.rng.randn(cfg.N_sc)
                      + 1j * self.rng.randn(cfg.N_sc)))

        return {
            'H_eff_B': H_eff_B + noise_B,
            'H_eff_E': H_eff_E + noise_E,
            'phases': np.zeros(cfg.N + cfg.M_eff),
            'psi_n': psi_n,
            'phi_g': phi_g,
        }

    def probing_round_with_phases(self, phases: np.ndarray,
                                   sigma_n: float = None) -> dict:
        """
        Compute effective channel using PRE-GENERATED QRNG phases.
        Used for TDD reciprocity: same phases, independent noise at Alice/Bob.

        Args:
            phases: Array of N+M_eff QRNG phase values in [0, 2π)
            sigma_n: Noise variance (default: cfg.sigma_B2 for Bob)
        """
        if sigma_n is None:
            sigma_n = cfg.sigma_B2

        psi_n = phases[:cfg.N]
        phi_g = phases[cfg.N:]

        H_eff_B = np.zeros((cfg.N, cfg.N_sc), dtype=complex)
        H_eff_E = np.zeros(cfg.N_sc, dtype=complex)

        for n in range(cfg.N):
            for k in range(cfg.N_sc):
                g = cfg.grouping_function(k)
                H_eff_B[n, k] = (self.H_AB[n, k]
                                 * np.exp(1j * psi_n[n])
                                 * np.exp(1j * phi_g[g]))
                geo_phase = np.exp(-1j * 2 * np.pi * n * cfg.d
                                   * np.sin(self.theta_E) * cfg.f_c / 3e8)
                H_eff_E[k] += (self.H_AE[n, k]
                               * np.exp(1j * psi_n[n])
                               * np.exp(1j * phi_g[g])
                               * geo_phase)

        noise_B = (np.sqrt(sigma_n / 2)
                   * (self.rng.randn(cfg.N, cfg.N_sc)
                      + 1j * self.rng.randn(cfg.N, cfg.N_sc)))
        noise_E = (np.sqrt(cfg.sigma_E2 / 2)
                   * (self.rng.randn(cfg.N_sc)
                      + 1j * self.rng.randn(cfg.N_sc)))

        return {
            'H_eff_B': H_eff_B + noise_B,
            'H_eff_E': H_eff_E + noise_E,
            'phases': phases,
            'psi_n': psi_n,
            'phi_g': phi_g,
        }
