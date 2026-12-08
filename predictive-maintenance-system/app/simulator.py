import random
import math
from datetime import datetime, timezone
from typing import Dict, Optional

MACHINES = [
    {"id": "TURBINE-01", "name": "Gas Turbine Alpha", "location": "Plant A - Line 1"},
    {"id": "COMPRESSOR-02", "name": "Centrifugal Compressor B", "location": "Plant A - Line 2"},
    {"id": "PUMP-03", "name": "High-Pressure Coolant Pump", "location": "Plant B - Cooling Bay"},
]

class SensorStreamSimulator:
    def __init__(self):
        self.tick = 0
        self.forced_fault_machine: Optional[str] = None
        self.fault_remaining_ticks: int = 0
        self.drift_offset: Dict[str, float] = {m["id"]: 0.0 for m in MACHINES}
        # Last known valid values for forward-fill imputation on missing telemetry
        self.last_valid: Dict[str, Dict[str, float]] = {
            m["id"]: {
                "temperature_c": 71.0,
                "vibration_mms": 2.4,
                "pressure_bar": 6.2,
                "rpm": 1480.0,
                "power_kw": 42.0,
                "acoustic_db": 76.0,
            }
            for m in MACHINES
        }

    def trigger_fault_simulation(self, machine_id: str, duration_ticks: int = 12):
        """Injects progressive degradation on a selected machine for live demo testing."""
        self.forced_fault_machine = machine_id
        self.fault_remaining_ticks = duration_ticks

    def reset_fault_simulation(self):
        self.forced_fault_machine = None
        self.fault_remaining_ticks = 0
        for k in self.drift_offset:
            self.drift_offset[k] = 0.0

    def next_reading(self, machine: dict) -> dict:
        self.tick += 1
        m_id = machine["id"]

        # Simulate gradual sensor drift over time
        self.drift_offset[m_id] = min(4.5, self.drift_offset[m_id] + random.uniform(-0.02, 0.05))
        drift_detected = self.drift_offset[m_id] > 3.0

        is_faulting = (self.forced_fault_machine == m_id and self.fault_remaining_ticks > 0)
        if is_faulting:
            self.fault_remaining_ticks -= 1
            if self.fault_remaining_ticks == 0:
                self.forced_fault_machine = None

        wave = math.sin(self.tick / 6.0)
        if is_faulting:
            temp = random.uniform(89.0, 99.5)
            vib = random.uniform(5.8, 8.2)
            press = random.uniform(4.1, 4.9)
            rpm = random.uniform(1680, 1790)
            power = random.uniform(54.0, 63.0)
            acoustic = random.uniform(89.0, 98.0)
        else:
            temp = 71.5 + 2.0 * wave + self.drift_offset[m_id] + random.gauss(0, 1.4)
            vib = max(0.6, 2.4 + 0.3 * wave + random.gauss(0, 0.35))
            press = 6.2 + 0.15 * wave + random.gauss(0, 0.2)
            rpm = 1480 + 25 * wave + random.gauss(0, 18)
            power = 18.0 + 0.015 * rpm + 0.8 * vib + random.gauss(0, 0.8)
            acoustic = 68.0 + 2.4 * vib + 0.05 * temp + random.gauss(0, 1.1)

        raw_metrics = {
            "temperature_c": round(temp, 2),
            "vibration_mms": round(vib, 2),
            "pressure_bar": round(press, 2),
            "rpm": round(rpm, 1),
            "power_kw": round(power, 2),
            "acoustic_db": round(acoustic, 2),
        }

        # Simulate 4% packet drop / missing sensor reading and apply resilient forward-fill
        imputed_fields = []
        clean_metrics = {}
        for key, val in raw_metrics.items():
            if random.random() < 0.04 and not is_faulting:
                clean_metrics[key] = self.last_valid[m_id][key]
                imputed_fields.append(key)
            else:
                clean_metrics[key] = val
                self.last_valid[m_id][key] = val

        return {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "machine_id": m_id,
            "machine_name": machine["name"],
            "location": machine["location"],
            "metrics": clean_metrics,
            "data_quality": {
                "imputed_fields": imputed_fields,
                "drift_detected": drift_detected,
                "drift_offset_c": round(self.drift_offset[m_id], 2)
            }
        }
