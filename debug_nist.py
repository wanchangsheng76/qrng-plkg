"""Debug: NIST key bias investigation — trace entropy from QRNG → H_eff → key bits."""
import numpy as np
from pathlib import Path
import config as cfg
from channel import ChannelSimulator
from csi_processing import extract_key_bits

print("=== NIST Key Bias Debug ===")

# 1. Raw QRNG byte distribution
print("\n[1] QRNG.dat raw byte distribution:")
qrng_path = Path(cfg.QRNG_FILE)
raw_bytes = np.fromfile(qrng_path, dtype=np.uint8, count=1_000_000)
ones = np.sum(np.unpackbits(raw_bytes))
total = len(raw_bytes) * 8
print(f"  Bits: {ones} ones / {total} total = {ones/total:.6f}")
print(f"  Bytes mean: {raw_bytes.mean():.2f} (expected ~127.5)")

# 2. Phase distribution from ChannelSimulator
print("\n[2] H_eff phase distribution from ChannelSimulator:")
chan = ChannelSimulator(seed=42)
phases = []
for t in range(500):
    r = chan.probing_round(is_qrng=True)
    csi = r['H_eff_B']
    p = np.angle(csi)
    phases.extend(p.flatten())
phases = np.array(phases)
print(f"  Phase mean: {np.mean(phases):.6f} (expected ~0)")
print(f"  Phase std: {np.std(phases):.6f}")
# Distribution of signs
pos = np.sum(phases > 0)
neg = np.sum(phases < 0)
print(f"  Phase>0: {pos}, Phase<0: {neg}, ratio: {pos/(pos+neg):.6f}")

# 3. extract_key_bits output for phase-only 1-bit
print("\n[3] extract_key_bits(phase-only, 1-bit) output:")
chan2 = ChannelSimulator(seed=42)
all_bits = []
for t in range(200):
    r = chan2.probing_round(is_qrng=True)
    bits = extract_key_bits(r['H_eff_B'], use_amplitude=False, use_phase=True, bits=1)
    all_bits.extend(bits)
all_bits = np.array(all_bits)
ones_count = np.sum(all_bits)
print(f"  Total bits: {len(all_bits)}, ones: {ones_count}, zeroes: {len(all_bits)-ones_count}")
print(f"  Ratio: {ones_count/len(all_bits):.6f}")

# 4. Replicate 1-bit extraction manually to find bias source
print("\n[4] Manual 1-bit phase extraction analysis:")
chan3 = ChannelSimulator(seed=42)
manual_bits = []
raw_phases = []
for t in range(200):
    r = chan3.probing_round(is_qrng=True)
    csi = r['H_eff_B']
    phase = np.angle(csi)
    raw_phases.extend(phase.flatten())
    # Standard 1-bit: phase ∈ [0,π) → 1, phase ∈ [π,2π) → 0
    for p in phase.flatten():
        manual_bits.append(1 if (p % (2*np.pi)) < np.pi else 0)
manual_bits = np.array(manual_bits)
raw_phases = np.array(raw_phases)
print(f"  Raw phase range: [{np.min(raw_phases):.4f}, {np.max(raw_phases):.4f}]")
print(f"  Phase bins: >0:{np.sum(raw_phases>0)}, <0:{np.sum(raw_phases<0)}")
# Use explicit [-π,π) range: [0,π)→1, [-π,0)→0
for p_raw in raw_phases:
    pass  # already using np.angle which returns [-π,π)
manual_ones = np.sum(manual_bits)
print(f"  Manual 1-bit: ones={manual_ones}/total={len(manual_bits)}={manual_ones/len(manual_bits):.6f}")
print(f"  Expected 0.5, bias = {abs(manual_ones/len(manual_bits)-0.5)*100:.2f}%")

# 5. Check extract_key_bits source code for quantization logic
print("\n[5] Checking extract_key_bits implementation...")
import inspect
src = inspect.getsource(extract_key_bits)
print(src[:2000])

print("\n=== Debug complete ===")
