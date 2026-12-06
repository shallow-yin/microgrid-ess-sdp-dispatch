from dataclasses import dataclass


@dataclass(frozen=True)
class ModelConfig:
    dt_h: float = 1.0 / 6.0
    eta_ch: float = 0.9
    eta_dis: float = 0.9
    e_min_kwh: float = 1200.0
    e_max_kwh: float = 10800.0
    p_max_kw: float = 5000.0
    e_initial_kwh: float = 6000.0
    e_final_kwh: float = 6000.0
    mip_gap: float = 1e-6
    tolerance: float = 1e-5

