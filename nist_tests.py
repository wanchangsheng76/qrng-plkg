"""
NIST STS Test Integration (§6.3.1)

Calls the compiled NIST STS 2.1.2 assess.exe from Python
and parses the results.
"""

import subprocess
import os
import tempfile
import numpy as np
import config as cfg


def bits_to_ascii_stream(key_bits: np.ndarray, outpath: str):
    """Convert boolean key bits to ASCII '0'/'1' stream for NIST STS."""
    bit_chars = np.where(key_bits, '1', '0')
    # NIST expects each bit as a single character
    with open(outpath, 'w') as f:
        f.write(''.join(bit_chars))
    return outpath


def read_nist_results(results_dir: str) -> dict:
    """
    Parse NIST STS output from the experiments/AlgorithmTesting directory.

    Returns dict mapping test_name -> {'p_value': float, 'pass': bool}.
    """
    results = {}
    final_report = os.path.join(results_dir, 'finalAnalysisReport.txt')
    if not os.path.exists(final_report):
        return results

    with open(final_report, 'r') as f:
        lines = f.readlines()

    current_test = None
    for line in lines:
        # Look for test result lines: "p-value      = 0.xxxxxx"
        if 'p-value' in line.lower():
            p_val = float(line.split('=')[-1].strip())
            if current_test:
                results[current_test] = {
                    'p_value': p_val,
                    'pass': p_val > 0.01
                }
        elif line.strip() and not line.startswith('-') and not line.startswith(' ' * 10):
            # Possible test name
            name = line.strip()
            if name and not name.startswith('The') and not name.startswith('Results'):
                current_test = name

    return results


def run_nist_tests(key_bits: np.ndarray,
                   bitstream_path: str | None = None) -> dict:
    """
    Run the full NIST SP 800-22 test suite on a key sample.

    Args:
        key_bits: Boolean array of key bits (≥ 1 Mbit)
        bitstream_path: Path to write the ASCII bitstream

    Returns:
        dict with test results.
    """
    if len(key_bits) < 100_000:
        print(f"[NIST] Warning: Only {len(key_bits)} bits — "
              f"NIST recommends ≥ 1,000,000 bits")

    # Truncate to first 1 Mbit for standard testing
    bits = key_bits[:min(len(key_bits), cfg.NIST_BITS)]

    # Write ASCII bitstream
    if bitstream_path is None:
        bitstream_path = os.path.join(tempfile.gettempdir(), 'nist_bitstream.txt')
    bits_to_ascii_stream(bits, bitstream_path)
    print(f"[NIST] Bitstream written: {bitstream_path} ({len(bits)} bits)")

    # Run NIST STS
    exe = os.path.abspath(cfg.NIST_EXE)
    if not os.path.exists(exe):
        print(f"[NIST] ERROR: assess.exe not found at {exe}")
        return {}

    # NIST STS: <stream length> as argument, then menu inputs on stdin
    # NIST STS menu flow:
    # 0→Input File, path, 1→apply all, 6 blank→default params, 1→1 bitstream, 0→run
    stream_len = len(bits)
    input_script = f"0\n{bitstream_path}\n1\n\n\n\n\n\n\n1\n0\n"
    try:
        result = subprocess.run(
            [exe, str(stream_len)],
            input=input_script,
            capture_output=True,
            text=True,
            timeout=300,
            cwd=os.path.dirname(exe)
        )
    except subprocess.TimeoutExpired:
        print("[NIST] ERROR: assess.exe timed out")
        return {}
    except FileNotFoundError:
        print(f"[NIST] ERROR: {exe} not found")
        return {}

    # Parse results from the experiments/AlgorithmTesting directory
    nist_dir = os.path.dirname(exe)
    results_dir = os.path.join(nist_dir, 'experiments', 'AlgorithmTesting')
    if not os.path.exists(results_dir):
        # Try the data directory structure inside the exe's folder
        for root, dirs, files in os.walk(nist_dir):
            if 'finalAnalysisReport.txt' in files:
                results_dir = root
                break

    if not os.path.exists(os.path.join(results_dir, 'finalAnalysisReport.txt')):
        print(f"[NIST] Could not find finalAnalysisReport.txt in {results_dir}")
        # Print assess.exe output for debugging
        print(result.stdout[-500:] if result.stdout else "No stdout")
        return {}

    nist_results = read_nist_results(results_dir)

    # Summarize
    n_passed = sum(1 for v in nist_results.values() if v['pass'])
    n_total = len(nist_results)
    print(f"[NIST] {n_passed}/{n_total} tests passed")

    return nist_results


def run_entropy_estimation(key_bits: np.ndarray) -> dict:
    """
    Estimate min-entropy using 4 estimators (approx. NIST 800-90B).

    Since the full NIST 800-90B suite is complex, we implement
    lightweight approximations of the IOH/MCV/Collision/Markov estimators.
    """
    bits = key_bits.astype(np.int32)[:min(len(key_bits), cfg.NIST_BITS)]
    # Convert to bytes for entropy estimation
    n_bytes = len(bits) // 8
    bytes_data = np.packbits(bits[:n_bytes * 8].reshape(-1, 8))

    # MCV estimator
    unique, counts = np.unique(bytes_data, return_counts=True)
    p_max = counts.max() / len(bytes_data)
    mcv = -np.log2(p_max) if p_max > 0 else 0.0

    # Collision estimator (simplified)
    total = len(bytes_data)
    collision_sum = np.sum(counts * (counts - 1))
    p_collision = collision_sum / (total * (total - 1)) if total > 1 else 1.0
    collision_entropy = -np.log2(p_collision) if p_collision > 0 and p_collision < 1 else 0.0

    # Markov estimator (simplified — use lag-1 transition)
    trans = np.zeros((256, 256))
    for i in range(len(bytes_data) - 1):
        trans[bytes_data[i], bytes_data[i + 1]] += 1
    trans_norm = trans / (trans.sum(axis=1, keepdims=True) + 1e-10)
    markov_entropy = 0.0
    for r in range(256):
        if trans[r].sum() > 0:
            row_entropy = -np.sum(trans_norm[r] * np.log2(trans_norm[r] + 1e-10))
            markov_entropy += trans[r].sum() / total * row_entropy
    markov_entropy = min(markov_entropy, 8.0)

    # t-Tuple estimator (t=2)
    tuple_counts = {}
    for i in range(len(bytes_data) - 1):
        pair = (bytes_data[i], bytes_data[i + 1])
        tuple_counts[pair] = tuple_counts.get(pair, 0) + 1
    t_tuple_max = max(tuple_counts.values()) / total if tuple_counts else 1.0
    t_tuple_entropy = -np.log2(t_tuple_max) if t_tuple_max > 0 and t_tuple_max < 1 else 0.0

    return {
        'MCV': round(mcv / 8.0, 3),       # Normalized to [0,1]
        'Collision': round(collision_entropy / 8.0, 3),
        'Markov': round(markov_entropy / 8.0, 3),
        't-Tuple': round(t_tuple_entropy / 8.0, 3),
    }
