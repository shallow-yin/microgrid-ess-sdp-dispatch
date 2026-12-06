"""问题二·分项方案的全部参数与路径（一次冻结）。

所有阈值集中在此，改动本文件即改动本方案的对外数字；路径常量也在这里，任何模块
`from config import ...` 就能同时拿到参数与附件位置。
"""

from __future__ import annotations

import datetime as _dt
from dataclasses import dataclass, field
from pathlib import Path
import os


# ══════════════════════════════════════════════════════════════════════════════
# 1、模型参数（原 config2.py）
# ══════════════════════════════════════════════════════════════════════════════
# 问题二模型参数。
#
# 与问题一共用储能物理常数；新增紧急购电惩罚倍数、跨日连续、残差情景与
# 收缩转移核等参数。所有阈值集中在此，回测口径一次冻结。




@dataclass(frozen=True)
class Model2Config:
    # —— 储能物理常数（与问题一完全一致）
    dt_h: float = 1.0 / 6.0
    eta_ch: float = 0.9
    eta_dis: float = 0.9
    e_min_kwh: float = 1200.0
    e_max_kwh: float = 10800.0
    p_max_kw: float = 5000.0

    # —— 问题二经济口径
    penalty: float = 5.0                 # 紧急购电单价倍数 5c_t
    e_initial_kwh: float = 6000.0        # 2025-01-01 00:00 初值（附录1）

    # —— v2 唯一日前预测器
    load_shape_days: int = 3             # 最近最多 3 个同类型日的归一化形状
    type_switch_window_days: int = 35    # 日类型切换环比中位数的回看窗口
    mature_forecast_start: int = 14      # 1 月 15 日起形成正式预测残差（索引 14）
    pv_history_days: int = 7             # 光伏最近最多 7 个已结束日同刻均值

    # —— 残差情景库与三状态离散
    max_history_days: int = 30           # M = min(30, d-1)
    min_state_days: int = 5              # 残差样本不足时退化为单状态（K=1）
    n_windows: int = 6                   # 6 个 4 小时宏观窗，每窗 24 个时段
    shrink_lambda: float = 5.0           # Laplace 收缩强度 λ
    quantile_u: float = 0.8              # 候选二使用的经验分位
    use_lp_candidate: bool = False       # 不启用未入选的共享情景 LP 候选

    # —— 回测区间
    warmup_start: _dt.date = _dt.date(2025, 1, 1)
    backtest_start: _dt.date = _dt.date(2025, 2, 1)
    backtest_end: _dt.date = _dt.date(2025, 12, 31)

    # —— 数值容差与折点剪枝
    tol: float = 1e-9
    max_segments: int = 400              # 条件期望折点数上限（触发弦偏差剪枝）
    prune_eps: float = 0.02              # 单次剪枝允许的 sup 偏差（元）；全天误差 ≤ 432·eps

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


# 充放电量与 result2 模板一致的六个 4 小时块（小时边界）
BLOCKS: tuple[tuple[int, int], ...] = ((0, 4), (4, 8), (8, 12), (12, 16), (16, 20), (20, 24))

DEFAULT = Model2Config()


# ══════════════════════════════════════════════════════════════════════════════
# 2、路径（原 paths.py）
# ══════════════════════════════════════════════════════════════════════════════
# 本目录即运行根：目录内各模块互相以裸名 import，因此入口脚本（main.py、
# tests/test_constructed.py）只要把本目录挂到 sys.path 就够了，不需要单独的路径引导模块。
# 附件在上级 2026C题\附件；导出模板是其中的附件5。

HERE = Path(__file__).resolve().parent          # 支撑材料/问题2代码/
# 运行者可设置 CUMCM_ROOT；默认仍定位到本项目中的 2026C题 目录。
ROOT = Path(os.environ.get("CUMCM_ROOT", HERE.parents[1] / "2026数学建模" / "2026C题"))
DATA = ROOT / "附件"
TEMPLATE_DIR = DATA / "附件5"
RESULTS = HERE / "results"
