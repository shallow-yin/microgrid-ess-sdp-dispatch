"""读入 data/model_input_10min.csv，组装成回测直接可用的数组。

对外只有 Data2（dates / price / net_kwh / load_kw / pv_kw）与 load_all()。
数据表 5 列：date、slot、电价_实时（附件4）、负载_kW、光伏实际_kW（附件2），
按 date+slot 对齐成 365×144。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from config import DATA, Model2Config


@dataclass
class Data2:
    price: np.ndarray        # (365,144) 元/kWh，附件4 实时波动电价（逐日不同）
    net_kwh: np.ndarray      # (365,144) 净负荷电量，n = (负荷-光伏)·Δt
    load_kw: np.ndarray      # (365,144) 小区负载功率
    pv_kw: np.ndarray        # (365,144) 光伏实际出力功率
    dates: pd.DatetimeIndex  # (365,) 2025-01-01 … 2025-12-31


def load_all(cfg: Model2Config = Model2Config(), data_dir: Path | None = None) -> Data2:
    data_dir = Path(data_dir) if data_dir is not None else DATA
    m = pd.read_csv(data_dir / "model_input_10min.csv", encoding="utf-8-sig")
    if m.shape[0] != 365 * 144:
        raise ValueError(f"model_input 行数 {m.shape[0]}，应为 52560")
    m["date"] = pd.to_datetime(m["date"])
    m = m.sort_values(["date", "slot"]).reset_index(drop=True)

    price = m["电价_实时"].to_numpy(dtype=float).reshape(365, 144)
    load_kw = m["负载_kW"].to_numpy(dtype=float).reshape(365, 144)
    pv_kw = m["光伏实际_kW"].to_numpy(dtype=float).reshape(365, 144)
    if (price < 0).any():
        raise ValueError("实时电价出现负值，与结算口径不符")

    net_kwh = (load_kw - pv_kw) * cfg.dt_h
    dates = pd.DatetimeIndex(m["date"].drop_duplicates())
    return Data2(price=price, net_kwh=net_kwh, load_kw=load_kw, pv_kw=pv_kw, dates=dates)


def day_index(dates: pd.DatetimeIndex, when) -> int:
    """把日期映射成 0..364 的日索引。"""
    stamp = pd.Timestamp(when)
    pos = dates.get_indexer([stamp])[0]
    if pos < 0:
        raise KeyError(f"{stamp.date()} 不在日期范围内。")
    return int(pos)
