"""问题二主程序：滚动回测 → 汇总表 → 出图 → 导出 result2.xlsx。

    python main.py                  # 完整回测 2025-02-01 ~ 2025-12-31
    python main.py --days 40        # 只跑前 40 天（含 1 月预热），用于快速自检
    python main.py --no-plot        # 跳过绘图
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from backtest import daily_frame, run
from config import Model2Config, RESULTS
from data_io import load_all
from export_result2 import export


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="问题二：日前采购 - 日内因果调度的滚动回测")
    ap.add_argument("--days", type=int, default=None, help="只回测前 N 个自然日（用于自检）")
    ap.add_argument("--out", type=Path, default=RESULTS, help="输出目录")
    ap.add_argument("--no-plot", action="store_true", help="跳过绘图")
    ap.add_argument("--no-export", action="store_true", help="不写 result2.xlsx")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cfg = Model2Config()
    data = load_all(cfg)

    print("=" * 68)
    print("问题二：日前采购 — 日内因果调度的滚动回测")
    print(f"正式回测区间 {cfg.backtest_start} ~ {cfg.backtest_end}，1 月为冷启动预热期")
    print("=" * 68)
    result = run(cfg, data=data, limit=args.days, verbose=True)

    summary = result.summary()
    std_cost, base = result.standardised_cost()
    summary = pd.concat([summary, pd.DataFrame([
        {"项": "年末标准化后总费用(元)", "值": std_cost},
        {"项": "标准化基准 H̄(6000) (元)", "值": base},
    ])], ignore_index=True)

    print("\n—— 汇总 ——")
    with pd.option_context("display.float_format", lambda v: f"{v:,.4f}"):
        print(summary.to_string(index=False))

    table = daily_frame(result)
    table.to_csv(args.out / "问题二 逐日运行明细.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(args.out / "问题二 汇总指标.csv", index=False, encoding="utf-8-sig")

    # 绘图属于论文展示的后处理，支撑材料仅保留求解、结算和 Excel 导出。
    if not args.no_export:
        path = export(result, out=args.out / "result2.xlsx", cfg=cfg)
        print(f"已写出 {path}")


if __name__ == "__main__":
    main()
