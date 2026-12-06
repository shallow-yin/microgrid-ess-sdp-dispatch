"""读入附件、对齐时间轴，组装成回测直接可用的数组。

对外只有 Data2（dates / price / net_kwh / load_kw / pv_kw）与 load_all()。时段一律按
**行序**对齐：附件1 的时刻标签是区间末端，跨表对齐不能按标签字符串匹配。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from config import DATA, Model2Config


# ══════════════════════════════════════════════════════════════════════════════
# 1、附件读取（原 data_io2.py）
# ══════════════════════════════════════════════════════════════════════════════
# 问题二数据读取：附件1 基准电价 + 附件2 全年实测负荷与光伏。
#
# 口径与问题一一致：附件1/附件2 的时间戳都是“时段末”，144 个时段为
# [0:00,0:10) … [23:50,24:00)，第 t 个时段用 t·10min 的时刻标注。
# 附件2 是“日期 × 144 时刻”的宽表，直接转成 (365, 144) 矩阵。




@dataclass
class Data2:
    price: np.ndarray        # (144,) 元/kWh，附件1 分时电价（每天相同）
    net_kwh: np.ndarray      # (365,144) 净负荷电量的实测值，n = (负荷-光伏)·Δt
    load_kw: np.ndarray      # (365,144) 小区负载功率
    pv_kw: np.ndarray        # (365,144) 光伏实际出力功率
    dates: pd.DatetimeIndex  # (365,) 2025-01-01 … 2025-12-31


def _wide_sheet(path: Path, sheet: str | int) -> tuple[np.ndarray, pd.DatetimeIndex]:
    """读附件2 的宽表：首列日期，其余 144 列为各时刻数值。"""
    frame = pd.read_excel(path, sheet_name=sheet, header=0)
    dates = pd.to_datetime(frame.iloc[:, 0])
    values = frame.iloc[:, 1:].to_numpy(dtype=float)
    if values.shape[1] != 144:
        raise ValueError(f"{path.name}/{sheet} 的时段列数为 {values.shape[1]}，应为 144。")
    if np.isnan(values).any():
        raise ValueError(f"{path.name}/{sheet} 存在缺失值。")
    return values, pd.DatetimeIndex(dates)


def load_all(cfg: Model2Config = Model2Config(), data_dir: Path | None = None) -> Data2:
    data_dir = Path(data_dir) if data_dir is not None else DATA

    a1 = pd.read_excel(data_dir / "附件1.xlsx", sheet_name=0, header=0)
    price_col = next(c for c in a1.columns if "电价" in str(c))
    price = pd.to_numeric(a1[price_col], errors="raise").to_numpy(dtype=float)
    if price.shape != (144,):
        raise ValueError(f"附件1 电价列长度为 {price.shape}，应为 144。")
    if (price < 0).any():
        raise ValueError("检测到负电价，与问题二结算口径不符。")

    load_kw, dates_l = _wide_sheet(data_dir / "附件2.xlsx", "小区负载")
    pv_kw, dates_p = _wide_sheet(data_dir / "附件2.xlsx", "光伏发电实际功率")
    if not dates_l.equals(dates_p):
        raise ValueError("附件2 两个工作表的日期不一致。")

    net_kwh = (load_kw - pv_kw) * cfg.dt_h
    return Data2(price=price, net_kwh=net_kwh, load_kw=load_kw, pv_kw=pv_kw, dates=dates_l)


def day_index(dates: pd.DatetimeIndex, when) -> int:
    """把日期映射成 0..364 的日索引。"""
    stamp = pd.Timestamp(when)
    pos = dates.get_indexer([stamp])[0]
    if pos < 0:
        raise KeyError(f"{stamp.date()} 不在附件2 的日期范围内。")
    return int(pos)
