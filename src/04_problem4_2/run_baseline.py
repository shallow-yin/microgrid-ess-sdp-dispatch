"""问题4-2 baseline 入口：波动电价下的日前采购 + 日内储能调度。

跑法：
    python run_baseline.py                 # 全年 334 天正式回测
    python run_baseline.py --days 45       # 快速自检（31 天预热 + 14 天正式）

输出：
    results/汇总指标.csv        全年汇总（总费用、紧急/弃电、节省率、年末库存等）
    results/逐日运行明细.csv    逐日明细（计划/充电/放电/紧急/弃电/费用/SOC）

在 Windows 上建议用 `python -X utf8 run_baseline.py` 避免控制台中文乱码。
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from backtest import daily_frame, run
from config import Model2Config, RESULTS
from data_io import load_all


def main() -> None:
    ap = argparse.ArgumentParser(description="问题4-2 baseline 波动电价回测")
    ap.add_argument("--days", type=int, default=None, help="只回测前 N 个自然日（自检用）")
    ap.add_argument("--out", type=Path, default=RESULTS, help="输出目录")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    cfg = Model2Config()
    data = load_all(cfg)

    print("=" * 64)
    print("问题4-2 baseline：波动电价（附件4）下的日前采购 — 日内储能调度")
    print(f"正式回测区间 {cfg.backtest_start} ~ {cfg.backtest_end}，1 月为冷启动预热期")
    print("=" * 64)

    result = run(cfg, data=data, limit=args.days, verbose=True)

    summary = result.summary()
    print("\n—— 汇总 ——")
    with pd.option_context("display.float_format", lambda v: f"{v:,.4f}"):
        print(summary.to_string(index=False))

    summary.to_csv(args.out / "汇总指标.csv", index=False, encoding="utf-8-sig")
    daily_frame(result).to_csv(args.out / "逐日运行明细.csv", index=False, encoding="utf-8-sig")
    print(f"\n已写出：{args.out / '汇总指标.csv'} 与 {args.out / '逐日运行明细.csv'}")


if __name__ == "__main__":
    main()
