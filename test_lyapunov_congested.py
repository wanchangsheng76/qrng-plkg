"""Quick Lyapunov test with congestion — tight capacity."""
import config as cfg
from lyapunov_scheduler import LyapunovScheduler, round_robin_scheduler

n_sensors = 500
n_slots = 400

# Override: set probing bandwidth so capacity ≈ 1.1× demand (barely feasible)
old_bprobe = cfg.B_probe
# Demand = 500 sensors * 1.5 kbps * 0.05s = 37,500 bits/slot
# Need: N_max * C_s * B_probe * tau ≈ 1.1 * demand
# B_probe = 1.1 * 37500 / (4 * 6.22 * 0.05) ≈ 33 kHz
cfg.B_probe = 33000  # 33 kHz probing bandwidth

for V in [1, 10, 100, 1000, 10000]:
    sched = LyapunovScheduler(V=V, n_sensors=n_sensors)
    r = sched.run(n_slots)
    print(f"V={V:5d}: delay={r['avg_delay_slots']:.1f} slots, cost={r['avg_cost_Mbits']:.1f}")

rr = round_robin_scheduler(n_sensors=n_sensors, n_slots=n_slots)
print(f"RR:    delay={rr['avg_delay_slots']:.1f} slots, cost={rr['avg_cost_Mbits']:.1f}")

cfg.B_probe = old_bprobe  # restore
