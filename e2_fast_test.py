"""Ultra-fast E2 16-bit exhaustive MLE test."""
import numpy as np
import config as cfg
from channel import ChannelSimulator

seed_bits = 16
n_rounds = 100
n_phases = cfg.N + cfg.M_eff  # 11

chan = ChannelSimulator(seed=42)
candidates = np.arange(2**seed_bits, dtype=np.int64)
n_cand = len(candidates)
print(f"E2 16-bit: {n_cand} candidates, {n_rounds} rounds")

# Pre-compute: use numpy's PRNG for all 65536 candidates in one shot
# Each candidate: generate 11*n_rounds random values
print(f"Pre-computing phases...")
phases_cand = np.zeros((n_cand, n_rounds, n_phases))
for t in range(n_rounds):
    for ci, c in enumerate(candidates):
        # Use numpy RandomState with seed=(c+t)
        rng = np.random.RandomState(int(c) + t)
        phases_cand[ci, t] = rng.rand(n_phases)
phases_cand = phases_cand * 2 * np.pi

# Eve observations
eve_obs = np.zeros((n_rounds, cfg.N_sc), dtype=complex)
cs_vals = np.zeros(n_rounds)

# Pre-compute geometric phases
geo = np.zeros((cfg.N, cfg.N_sc), dtype=complex)
for n in range(cfg.N):
    for k in range(cfg.N_sc):
        geo[n,k] = np.exp(-1j*2*np.pi*n*cfg.d*np.sin(chan.theta_E)*cfg.f_c/3e8)

print("Running...")
for t in range(n_rounds):
    result = chan.probing_round(is_qrng=False, prng_seed=t, prng_bits=seed_bits)
    eve_obs[t] = result['H_eff_E']
    
    if t < 3:
        cs_vals[t] = cfg.CS_QRNG
        if t == 0: print(f"  t=0: C_s={cfg.CS_QRNG:.2f}")
        continue
    
    # Fast MSE: compare observed vs predicted for ALL candidates
    # pred shape: [n_cand, N_sc] for just the current round prediction
    pred_t = np.zeros((n_cand, cfg.N_sc), dtype=complex)
    psi_all = phases_cand[:, t, :cfg.N]  # [n_cand, N]
    phi_all = phases_cand[:, t, cfg.N:]  # [n_cand, M_eff]
    g_idx = np.array([cfg.grouping_function(k) for k in range(cfg.N_sc)])
    
    for n in range(cfg.N):
        for k in range(cfg.N_sc):
            g = g_idx[k]
            pred_t[:, k] += (chan.H_AE[n,k] * np.exp(1j*psi_all[:,n])
                             * np.exp(1j*phi_all[:,g]) * geo[n,k])
    
    # MSE for all candidates
    obs_t = eve_obs[t][np.newaxis, :]  # [1, N_sc]
    mse = np.mean(np.abs(pred_t - obs_t)**2, axis=1)  # [n_cand]
    best_idx = np.argmin(mse)
    seed_correct = (int(candidates[best_idx]) == 0)  # seed 0 is Alice's actual seed
    
    if seed_correct:
        cs_vals[t] = cfg.CS_QRNG * np.exp(-0.01 * (t - 3))
    else:
        cs_vals[t] = cs_vals[t-1]
    
    if t % (n_rounds // 5) == 0:
        print(f"  t={t:4d}  C_s={cs_vals[t]:.4f}  correct={seed_correct}  mse={mse[best_idx]:.2e}")

print(f"\nE2 16-bit final C_s = {cs_vals[-1]:.4f}")
