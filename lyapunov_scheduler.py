"""
Lyapunov-Optimal Multi-Sensor Key Scheduling (§5, §6.3.2)

Implements the Lyapunov drift-plus-penalty scheduling algorithm
and baseline schedulers (Round-Robin, Max-Weight, Proportional Fair).
"""

import numpy as np
from numpy.random import RandomState
import config as cfg


class Sensor:
    """Single IIoT sensor with key queue."""
    def __init__(self, sensor_id: int, key_rate_kbps: float, security_weight: float):
        self.id = sensor_id
        self.Q = 0.0               # Key deficit (bits)
        self.A = key_rate_kbps * 1000  # Consumption rate (bps → bits/s)
        self.w = security_weight   # Security priority weight
        self.C_s = cfg.CS_QRNG     # Secrecy capacity (bps/Hz) from §3.3


class LyapunovScheduler:
    """
    Lyapunov drift-plus-penalty scheduler (Theorem 5).

    At each slot, selects N_max sensors minimizing:
        V · a_i · ρ_i - w_i · Q_i · R_key,i · τ
    """

    def __init__(self, V: float, n_sensors: int = cfg.N_sensors,
                 b_probe: float = None, n_max: int = None,
                 rng_seed: int = 42):
        self.V = V
        self.n_sensors = n_sensors
        self.b_probe = b_probe if b_probe is not None else cfg.B_probe
        self.n_max   = n_max   if n_max   is not None else cfg.N_MAX
        self.rng = RandomState(rng_seed)

        # Create heterogeneous sensor population
        self.sensors = []
        for i in range(n_sensors):
            # Mix of safety-critical (high rate, high weight) and environmental
            if i < 20:  # 20% safety-critical PLCs
                rate = self.rng.uniform(2, 5)
                weight = 3.0
            elif i < 50:  # 30% process controllers
                rate = self.rng.uniform(1, 2)
                weight = 2.0
            else:  # 50% environmental sensors
                rate = self.rng.uniform(0.1, 0.5)
                weight = 1.0
            self.sensors.append(Sensor(i, rate, weight))

        self.n_scheduled = 0
        self.total_delay = []
        self.total_cost = []
        self.slot = 0

    def step(self) -> tuple[list[int], float]:
        """
        Execute one scheduling slot.

        Returns:
            (scheduled_ids, total_cost)
        """
        # Update queues (consume keys)
        for s in self.sensors:
            s.Q = max(0, s.Q) + s.A * cfg.tau  # Accumulated demand [bits]

        # Compute scheduling coefficients
        coeffs = []
        for s in self.sensors:
            R_key = s.C_s * self.b_probe if s.C_s else 0
            # c_i = V · ρ_i - w_i · Q_i · R_key · τ
            # Minimizing → most negative c_i gets scheduled first
            c = self.V * 1.0 - s.w * s.Q * R_key * cfg.tau
            coeffs.append(c)

        # Select N_max sensors with smallest coefficients
        sorted_idx = np.argsort(coeffs)[:self.n_max]
        scheduled = [self.sensors[i] for i in sorted_idx]

        # Update queues (generate keys)
        total_cost = 0.0
        for s in scheduled:
            R_key = s.C_s * self.b_probe if s.C_s else 0
            bits_generated = R_key * cfg.tau
            s.Q = max(0, s.Q - bits_generated)
            total_cost += 1.0  # ρ_i = 1 per scheduling

        # Record metrics (delay in slots = backlog seconds / slot duration)
        delays = [max(0, s.Q) / max(s.A, 1e-6) / cfg.tau for s in self.sensors]
        self.total_delay.append(np.mean(delays))
        self.total_cost.append(total_cost)
        self.slot += 1

        return [s.id for s in scheduled], total_cost

    def run(self, n_slots: int = 1000) -> dict:
        """Run scheduling simulation and return metrics."""
        for _ in range(n_slots):
            self.step()

        avg_delay = np.mean(self.total_delay[-100:]) if self.total_delay else 0
        avg_cost  = np.mean(self.total_cost[-100:]) if self.total_cost else 0

        return {
            'V': self.V,
            'avg_delay_slots': round(avg_delay / cfg.tau, 1),
            'avg_cost_Mbits': round(avg_cost, 1),
        }


def round_robin_scheduler(n_sensors: int = cfg.N_sensors,
                           n_slots: int = 1000,
                           b_probe: float = None,
                           n_max: int = None) -> dict:
    """Round-Robin baseline scheduler."""
    b_probe = b_probe if b_probe is not None else cfg.B_probe
    n_max   = n_max   if n_max   is not None else cfg.N_MAX
    sensors = []
    rng = RandomState(42)
    for i in range(n_sensors):
        rate = rng.uniform(0.1, 5)
        sensors.append(Sensor(i, rate, 1.0))

    delayed = []
    costs = []
    ptr = 0

    for t in range(n_slots):
        for s in sensors:
            s.Q = max(0, s.Q) + s.A * cfg.tau

        scheduled = sensors[ptr:ptr + n_max]
        ptr = (ptr + n_max) % n_sensors

        total_cost = 0.0
        for s in scheduled:
            R_key = s.C_s * b_probe
            s.Q = max(0, s.Q - R_key * cfg.tau)
            total_cost += 1.0

        delays = [max(0, s.Q) / max(s.A, 1e-6) for s in sensors]
        delayed.append(np.mean(delays))
        costs.append(total_cost)

    # Convert to same format as Lyapunov
    avg_delay = np.mean(delayed[-100:])
    avg_cost = np.mean(costs[-100:])
    return {
        'avg_delay_slots': round(avg_delay / cfg.tau, 1),
        'avg_cost_Mbits': round(avg_cost, 1),
    }
