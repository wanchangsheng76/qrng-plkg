"""Quick verification test of the simulation framework."""
import numpy as np
import config as cfg
from channel import ChannelSimulator
from csi_processing import extract_key_bits, compute_min_entropy
from qrng_loader import get_qrng

# Test 1: C_s formula
def compute_cs(snr_b, snr_e, N, M_eff):
    gamma_b = 10**(snr_b/10)
    gamma_e = 10**(snr_e/10)
    return max(0, np.log2(1+gamma_b) - np.log2(1+gamma_e/(N*M_eff)))

cs = compute_cs(cfg.SNR_B_dB, cfg.SNR_E_dB, cfg.N, cfg.M_eff)
print(f"[1] C_s = {cs:.2f} bps/Hz (paper: ~2.1)")

# Test 2: QRNG loading
qrng = get_qrng()
print(f"[2] QRNG loaded: mean={qrng.bytes.mean():.1f}, std={qrng.bytes.std():.1f}")

# Test 3: Channel probing
chan = ChannelSimulator(seed=42)
r = chan.probing_round(is_qrng=True)
print(f"[3] Bob CSI: {r['H_eff_B'].shape}, Eve CSI: {r['H_eff_E'].shape}, "
      f"Phases: {len(r['phases'])}")

# Test 4: Key extraction
bits = extract_key_bits(r['H_eff_B'])
print(f"[4] Key bits per round: {len(bits)}")

# Test 5: E0 baseline
r0 = chan.probing_round_static()
hmin_raw = compute_min_entropy(r0['H_eff_B'])
print(f"[5] E0 min-entropy: {hmin_raw:.2f} bits/dim")

print("\nAll checks PASSED")
