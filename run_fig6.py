"""
Fig 6: Lyapunov Scheduling — Robustness and Security-Priority Differentiation
  Panel (a): Delay vs capacity/demand ratio — Lyapunov vs Round-Robin
  Panel (b): Per-class delay breakdown at congested operating point
"""
import numpy as np
from pathlib import Path

import config as cfg
from lyapunov_scheduler import LyapunovScheduler, round_robin_scheduler

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

N_SLOTS     = 5000
N_SENSORS   = 100
V_FIXED     = 100  # moderate V for Lyapunov
N_MAX       = 1    # single-antenna probing — creates observable congestion
B_PROBE_SWEEP = np.logspace(np.log10(3e3), np.log10(200e3), 10)

FIG_DIR = Path(__file__).resolve().parent / "paper_figures"
FIG_DIR.mkdir(exist_ok=True)


def compute_capacity_demand_ratio(b_probe: float, n_max: int) -> float:
    r_key = cfg.CS_QRNG * b_probe
    cap_per_slot = n_max * r_key * cfg.tau
    avg_demand_per_slot = 1.0e3 * cfg.tau * N_SENSORS  # ~1 kbps avg × N
    return cap_per_slot / max(avg_demand_per_slot, 1e-6)


def run_lyapunov_with_breakdown(V: float, b_probe: float,
                                 n_max: int = N_MAX,
                                 n_slots: int = N_SLOTS) -> dict:
    """Return avg delay per sensor class (safety / process / enviro)."""
    sched = LyapunovScheduler(V, n_sensors=N_SENSORS,
                               b_probe=b_probe, n_max=n_max)
    for _ in range(n_slots):
        sched.step()

    class_delays = {"safety": [], "process": [], "enviro": []}
    for s in sched.sensors:
        d = max(0, s.Q) / max(s.A, 1e-6) / cfg.tau  # seconds → slots
        if s.w == 3.0:
            class_delays["safety"].append(d)
        elif s.w == 2.0:
            class_delays["process"].append(d)
        else:
            class_delays["enviro"].append(d)

    return {
        "overall": np.mean([max(0, s.Q) / max(s.A, 1e-6) / cfg.tau
                            for s in sched.sensors]),
        "safety":  np.mean(class_delays["safety"]),
        "process": np.mean(class_delays["process"]),
        "enviro":  np.mean(class_delays["enviro"]),
    }


def run_rr_with_breakdown(b_probe: float,
                           n_max: int = N_MAX,
                           n_slots: int = N_SLOTS) -> dict:
    """Round-Robin: all sensors treated equally → one avg."""
    result = round_robin_scheduler(n_sensors=N_SENSORS,
                                    n_slots=n_slots,
                                    b_probe=b_probe, n_max=n_max)
    return {
        "overall": result["avg_delay_slots"],
        "safety":  result["avg_delay_slots"],
        "process": result["avg_delay_slots"],
        "enviro":  result["avg_delay_slots"],
    }


def generate_fig6():
    print("=== Fig 6: Lyapunov Scheduling ===\n")

    # ─── Panel (a): Degradation sweep ──────────────
    print("Panel (a): Degradation sweep (V=100, N_MAX=1)")
    ratios, lyap_d, rr_d = [], [], []
    for bp in B_PROBE_SWEEP:
        ratio = compute_capacity_demand_ratio(bp, N_MAX)
        rl = run_lyapunov_with_breakdown(V_FIXED, bp)
        rr = run_rr_with_breakdown(bp)
        ratios.append(ratio)
        lyap_d.append(rl["overall"])
        rr_d.append(rr["overall"])
        print(f"  Bp={bp/1e3:6.1f}kHz  ratio={ratio:5.1f}  "
              f"Lyap={rl['overall']:8.1f}  RR={rr['overall']:8.1f}")

    # ─── Panel (b): Per-class delay @ congested ────
    b_congest = 10e3
    print(f"\nPanel (b): Per-class delay at B_probe={b_congest/1e3:.0f}kHz")
    lyap_class = run_lyapunov_with_breakdown(V_FIXED, b_congest)
    rr_class   = run_rr_with_breakdown(b_congest)
    print(f"  Lyapunov — safety:{lyap_class['safety']:.1f}  "
          f"process:{lyap_class['process']:.1f}  enviro:{lyap_class['enviro']:.1f}")
    print(f"  RR       — safety:{rr_class['safety']:.1f}  "
          f"process:{rr_class['process']:.1f}  enviro:{rr_class['enviro']:.1f}")

    # ─── Plot ──────────────────────────────────────
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.5, 3.8))

    # (a) Degradation robustness
    ax1.semilogy(ratios, lyap_d, 's-', color='green', linewidth=1.5,
                 markersize=6, label='Lyapunov ($V{=}100$)')
    ax1.semilogy(ratios, rr_d, 'o--', color='black', linewidth=1.2,
                 markersize=6, label='Round-Robin')
    ax1.axvline(x=1.0, color='red', linestyle=':', linewidth=0.8, alpha=0.5,
                label='stability boundary')
    ax1.set_xlabel('Capacity / demand ratio', fontsize=9)
    ax1.set_ylabel('Avg. key delivery delay [slots]', fontsize=9)
    ax1.set_title('(a) Degradation robustness ($N_{\\max}{=}1$)', fontsize=10)
    ax1.legend(fontsize=7.5, framealpha=0.85)
    ax1.grid(True, alpha=0.2, which='both')

    # (b) Per-class delay — security-priority differentiation
    categories = ['Safety-critical\nPLC ($w{=}3.0$)',
                  'Process\ncontrol ($w{=}2.0$)',
                  'Environmental\n($w{=}1.0$)']
    x = np.arange(len(categories))
    w = 0.3
    bars1 = ax2.bar(x - w/2, [lyap_class['safety'],
                               lyap_class['process'],
                               lyap_class['enviro']],
                     w, color='green', alpha=0.7, label='Lyapunov')
    bars2 = ax2.bar(x + w/2, [rr_class['safety'],
                               rr_class['process'],
                               rr_class['enviro']],
                     w, color='black', alpha=0.4, label='Round-Robin')
    ax2.set_ylabel('Avg. key delivery delay [slots]', fontsize=9)
    ax2.set_title(f'(b) Security-priority differentiation '
                  f'(ratio $\\approx$'
                  f'{compute_capacity_demand_ratio(b_congest,N_MAX):.1f}:1)',
                  fontsize=10)
    ax2.set_xticks(x)
    ax2.set_xticklabels(categories, fontsize=7.5)
    ax2.legend(fontsize=7.5, framealpha=0.85)
    ax2.grid(True, alpha=0.2, axis='y')

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig6_lyapunov_tradeoff.pdf", dpi=200,
                bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig6_lyapunov_tradeoff.png", dpi=200)
    print(f"\nFigure saved: {FIG_DIR / 'fig6_lyapunov_tradeoff.pdf'}")
    plt.close(fig)


if __name__ == "__main__":
    generate_fig6()
