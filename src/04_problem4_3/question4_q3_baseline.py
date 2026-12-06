"""问题四基线：沿用问题三滚动修约模型，替换为附件4实时波动电价。

不修改问题三源码。光伏预报、情景构造、储能控制与非对称修约结算均复用问题三；
唯一变化是将 ``电价_固定`` 替换为预处理主表中的 ``电价_实时``。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
# 支撑材料中已随本脚本附带问题三完整求解器。
Q3_DIR = HERE
if str(Q3_DIR) not in sys.path:
    sys.path.insert(0, str(Q3_DIR))

import question3 as q3  # noqa: E402


PRICE_COLUMN = "电价_实时"
ORIGINAL_LOAD_DATA = q3.load_data


def load_data_variable_price(cfg: q3.Config):
    """按问题三既有数据对齐读取，仅用附件4实时电价替换固定电价。"""
    dates, load, pv, _fixed_price, reference, release = ORIGINAL_LOAD_DATA(cfg)
    main = q3._read_csv(q3.DATA / "model_input_10min.csv")
    price = main[PRICE_COLUMN].to_numpy(float).reshape(365, 144)
    if not np.isfinite(price).all() or np.any(price <= 0):
        raise ValueError("附件4实时电价存在非正值或缺失值")
    if np.max(np.abs(price - price[0])) <= 1e-9:
        raise ValueError("实时电价未呈现跨日波动，拒绝误用固定电价")
    return dates, load, pv, price, reference, release


def run(days: int | None, out: Path, export: bool):
    # run() 内部从模块全局名称 load_data 调用；只在本进程覆写为实时电价版本。
    q3.load_data = load_data_variable_price
    summary, diag = q3.run(days=days, out=out, export=export)
    if export and days is None:
        generic = out / "result3.xlsx"
        named = out / "问题4_问题3基准_result.xlsx"
        if generic.exists():
            generic.replace(named)
    return summary, diag


def main() -> None:
    ap = argparse.ArgumentParser(description="问题四：问题三模型 + 附件4实时波动电价基准")
    ap.add_argument("--days", type=int, default=None, help="从1月1日开始运行的自然日数；全年默认365")
    ap.add_argument("--out", type=Path, default=HERE / "results" / "q3_variable_price_baseline")
    ap.add_argument("--no-export", action="store_true", help="不导出Excel模板")
    args = ap.parse_args()
    run(args.days, args.out, not args.no_export)


if __name__ == "__main__":
    main()
