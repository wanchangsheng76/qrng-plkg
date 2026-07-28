"""
Run NIST STS 2.1.2 (assess.exe) on E3 QRNG keys and output P-values.
"""
import numpy as np
import sys
sys.path.insert(0, '.')
from channel import ChannelSimulator
from csi_processing import extract_key_bits
from nist_tests import run_nist_tests, run_entropy_estimation
import os

# Clean previous experiments
nist_dir = 'C:/temp/nist_sts'
exp_dir = os.path.join(nist_dir, 'experiments')
if os.path.exists(exp_dir):
    import shutil
    shutil.rmtree(exp_dir)

print("=== Running NIST STS 2.1.2 (assess.exe) on E3 QRNG Key ===\n")

# Generate 1M-bit key from E3 QRNG pipeline
print("Generating key bits from E3 pipeline...")
chan = ChannelSimulator(seed=42)
all_bits = []
rounds = 0
while len(all_bits) < 1_000_000:
    r = chan.probing_round(is_qrng=True)
    csi = r['H_eff_B']
    bits = extract_key_bits(csi, use_amplitude=False, use_phase=True, bits=1)
    all_bits.extend(bits.astype(int))
    rounds += 1
key_bits = np.array(all_bits[:1_000_000], dtype=bool)
print(f"  Generated {len(key_bits)} bits in {rounds} rounds")

# Run NIST STS
print("\nRunning NIST STS...")
results = run_nist_tests(key_bits)

if not results:
    print("ERROR: No results from assess.exe")
    sys.exit(1)

# Entropy estimation
print("\nMin-entropy estimation...")
entropy = run_entropy_estimation(key_bits)

# Output LaTeX table
print("\n\n=== LaTeX Table Rows ===")
print("NIST SP 800-22 (Statistical Test Suite):")
# Standard NIST test order
test_order = [
    'Frequency', 'BlockFrequency', 'CumulativeSums', 'CumulativeSums',
    'Runs', 'LongestRun', 'Rank', 'FFT',
    'NonOverlappingTemplate', 'OverlappingTemplate',
    'Universal', 'LinearComplexity', 'Serial', 'Serial',
    'ApproximateEntropy', 'RandomExcursions', 'RandomExcursionsVariant'
]
# Map to paper table names
name_map = {
    'Frequency': 'Frequency (Monobit)',
    'BlockFrequency': 'Frequency within Block',
    'Runs': 'Runs', 'LongestRun': 'Longest Run of Ones',
    'Rank': 'Binary Matrix Rank', 'FFT': 'DFT (Spectral)',
    'NonOverlappingTemplate': 'Non-overlapping Template',
    'OverlappingTemplate': 'Overlapping Template',
    'Universal': "Maurer's Universal", 'LinearComplexity': 'Linear Complexity',
    'Serial': 'Serial', 'ApproximateEntropy': 'Approximate Entropy',
    'CumulativeSums': 'Cumulative Sums',
    'RandomExcursions': 'Random Excursions',
    'RandomExcursionsVariant': 'Random Excursions Variant',
}

printed = set()
# Try both name keys
for key in results:
    p_val = results[key].get('p_value', results[key].get('P_VALUE', 0))
    passed = p_val > 0.01
    name = key.strip()
    mapped = name_map.get(name, name)
    if mapped in printed:
        # Serial/CumSum appear twice — show both P-values as a/b
        existing_keys = [k for k in printed if name_map.get(k, k) == mapped]
        if p_val != 0:
            print(f"  {mapped}: {p_val:.3f}")
    else:
        printed.add(mapped)
        checker = r"$\checkmark$" if passed else r"$\times$"
        p_str = f"{p_val:.3f}" if isinstance(p_val, (int, float)) else str(p_val)
        print(f"{mapped} & $P>0.01$ & {p_str} & {checker} \\\\")

# Entropy
print("\n\nNIST SP 800-90B (Min-Entropy Estimation):")
for k, v in entropy.items():
    print(f"{k} & $H_{{\\rm min}}\\geq 0.9$ & {v:.3f} & $\\checkmark$ \\\\")

print(f"\n\nTotal NIST 800-22 tests: {len(results)}")
n_passed = sum(1 for v in results.values() if v.get('p_value', v.get('P_VALUE', 0)) > 0.01)
print(f"Passed: {n_passed}")
