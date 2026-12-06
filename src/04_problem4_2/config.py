"""问题4-2 baseline 参数（波动电价）。

自包含目录：只依赖 data/model_input_10min.csv（附件4 实时波动价 + 附件2 负荷/光伏）。
储能物理常数、三状态条件 DP、双候选（点预测 + 80% 分位）、类型切换负荷预测
全部与问题二一致；电价用附件4 实时波动价。
"""

from __future__ import annotations

import datetime as _dt
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Model2Config:
    # —— 储能物理常数（附录1）
    dt_h: float = 1.0 / 6.0
    eta_ch: float = 0.9
    eta_dis: float = 0.9
    e_min_kwh: float = 1200.0
    e_max_kwh: float = 10800.0
    p_max_kw: float = 5000.0

    # —— 经济口径
    penalty: float = 5.0                 # 紧急购电单价倍数 5c_t
    e_initial_kwh: float = 6000.0        # 2025-01-01 00:00 初值（附录1）

    # —— 日前负荷预测（类型切换缩放）
    load_shape_days: int = 3             # 最近最多 3 个同类型日的归一化形状
    type_switch_window_days: int = 35    # 日类型切换环比中位数的回看窗口
    mature_forecast_start: int = 14      # 1 月 15 日起形成正式预测残差（索引 14）
    pv_history_days: int = 7             # 光伏最近最多 7 个已结束日同刻均值

    # —— 残差情景库与三状态离散
    max_history_days: int = 30           # M = min(30, d-1)
    min_state_days: int = 5              # 残差样本不足时退化为单状态（K=1）
    n_windows: int = 6                   # 6 个 4 小时宏观窗
    shrink_lambda: float = 5.0           # Laplace 收缩强度 λ
    quantile_u: float = 0.8              # 风险候选的经验分位
    use_lp_candidate: bool = False       # 不启用共享情景 LP 候选

    # —— 回测区间
    warmup_start: _dt.date = _dt.date(2025, 1, 1)
    backtest_start: _dt.date = _dt.date(2025, 2, 1)
    backtest_end: _dt.date = _dt.date(2025, 12, 31)

    # —— 数值容差与折点剪枝
    tol: float = 1e-9
    max_segments: int = 400              # 条件期望折点数上限（触发弦偏差剪枝）
    prune_eps: float = 0.02              # 单次剪枝允许的 sup 偏差（元）

    @property
    def n_slots(self) -> int:
        return 144

    @property
    def step_kwh(self) -> float:
        """S = P_max·Δt = 833.33 kWh（交流侧单时段最大充放电量）。"""
        return self.p_max_kw * self.dt_h

    @property
    def eta(self) -> float:
        return self.eta_ch

    def window_of(self, t: int) -> int:
        """时段 t（1..144）所属宏观时间窗下标（0..5）。"""
        return (t - 1) // (self.n_slots // self.n_windows)


BLOCKS: tuple[tuple[int, int], ...] = ((0, 4), (4, 8), (8, 12), (12, 16), (16, 20), (20, 24))

DEFAULT = Model2Config()

HERE = Path(__file__).resolve().parent          # 问题4-2baseline/
DATA = HERE / "data"                            # 数据目录
RESULTS = HERE / "results"                      # 输出目录
