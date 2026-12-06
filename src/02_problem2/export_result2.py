"""把回测结果写入 result2.xlsx（附件5 模板的三个工作表）。

三张表都是**占位模板**：正式数据区被"⁝"省略号行折叠，因此导出时先删掉省略号行，
再按 2025-02-01…2025-12-31 共 334 天补齐行数，避免改写模板的结构与样式。

写入约定（与 问题1dp/export_result1.py 的结论一致）：
  · 计划购电量表的时间列标签比实际时段**晚一格**（第 1 列标签 0:10-0:20 实际对应
    0:00-0:10），标签本身是模板给定的，不能改，所以按**列序号**逐格填入，
    填完之后第 i 列的数值就是附件1 第 i 行的电量；
  · 电量、费用保留 6 位小数；
  · 全天购电量 / 全天购电费 只统计**计划购电**，紧急购电单列在第三张表，
    全天总费用 = 全天购电费 + Σ5c·b（在 main.py 的汇总与 CSV 中给出）。
"""
from __future__ import annotations

import sys
from copy import copy
from pathlib import Path

import numpy as np
from openpyxl import load_workbook

from backtest import BacktestResult
from config import Model2Config, RESULTS, TEMPLATE_DIR

ND = 6
TEMPLATE = TEMPLATE_DIR / "result2.xlsx"
BLOCK_LABELS = ["0:00-4:00", "4:00-8:00", "8:00-12:00",
                "12:00-16:00", "16:00-20:00", "20:00-24:00"]


def _clock_time(minutes: int):
    """供 充放电量 表的"时刻"列：0:00 用 time 对象、24:00 用字符串（Excel 无 24:00）。"""
    from datetime import time as dtime
    if minutes == 0:
        return dtime(0, 0)
    if minutes == 1440:
        return "24:00"
    return f"{minutes // 60}:{minutes % 60:02d}"


def _delete_ellipsis(ws) -> int:
    """删除占位省略号行，返回其行号（用于后续插行）。"""
    for r in range(1, ws.max_row + 1):
        if str(ws.cell(row=r, column=1).value) == "⁝":
            ws.delete_rows(r, 1)
            return r
    return ws.max_row + 1


def _clone_style(ws, src_row: int, dst_row: int, ncol: int) -> None:
    for c in range(1, ncol + 1):
        src = ws.cell(row=src_row, column=c)
        dst = ws.cell(row=dst_row, column=c)
        dst._style = copy(src._style)
        if src.number_format:
            dst.number_format = src.number_format


def write_plan(wb, result: BacktestResult) -> None:
    ws = wb["计划购电量"]
    for i, day in enumerate(result.days):
        row = 2 + i
        for t in range(len(day.q)):
            ws.cell(row=row, column=2 + t, value=round(float(day.q[t]), ND))
        ws.cell(row=row, column=146, value=round(float(day.q.sum()), ND))
        ws.cell(row=row, column=147, value=round(float(day.plan_cost), ND))


def write_charge(wb, result: BacktestResult) -> None:
    ws = wb["充放电量"]
    ell = _delete_ellipsis(ws)
    per = ws.max_row                                 # 删除后模板剩余行（3 个日块）
    need = 6 * len(result.days)
    if need > per - 1:
        ws.insert_rows(ell, need - (per - 1))
    for i, day in enumerate(result.days):
        base = 2 + 6 * i                             # 该日块首行
        for j, (chg, dis) in enumerate(zip(day.blocks_charge, day.blocks_discharge)):
            _clone_style(ws, 2 if j == 0 else 3, base + j, 6)
            ws.cell(row=base + j, column=2, value=BLOCK_LABELS[j])
            ws.cell(row=base + j, column=3, value=round(float(chg), ND))
            ws.cell(row=base + j, column=4, value=round(float(dis), ND))
        ws.cell(row=base, column=1, value=day.date.to_pydatetime())
        ws.cell(row=base, column=1).number_format = "yyyy-mm-dd"
        # 0:00 与 24:00 储电量：分别落在日块的前两个 4 小时块行
        ws.cell(row=base, column=5, value=_clock_time(0))
        ws.cell(row=base, column=6, value=round(float(day.e0), ND))
        ws.cell(row=base + 1, column=5, value=_clock_time(1440))
        ws.cell(row=base + 1, column=6, value=round(float(day.e_end), ND))


def _style_of(ws, row: int, ncol: int):
    """抓取模板某行的样式（必须在删行之前抓，删完就没有参照行了）。"""
    return [copy(ws.cell(row=row, column=c)._style) for c in range(1, ncol + 1)]


def _apply_style(ws, row: int, styles) -> None:
    for c, style in enumerate(styles, start=1):
        ws.cell(row=row, column=c)._style = copy(style)


def write_emergency(wb, result: BacktestResult) -> None:
    ws = wb["紧急购电量"]
    _delete_ellipsis(ws)
    head = _style_of(ws, 2, 3)          # 日期行样式（表4 的"2025/3/1"那一行）
    cont = _style_of(ws, 3, 3)          # 同日后续事件行的样式（日期列留空）
    ws.delete_rows(2, ws.max_row)                    # 清空占位数据行，重建
    row = 2
    for day in result.days:
        # 表4 的排法：日期只写在该天第一条事件行上，同日后续行的日期列留空；
        # 全天无紧急购电时同样占一行并显式记 0。
        events = day.events or [(None, 0.0)]
        for j, (label, kwh) in enumerate(events):
            _apply_style(ws, row, head if j == 0 else cont)
            if j == 0:
                ws.cell(row=row, column=1, value=day.date.to_pydatetime())
                # 日期格式必须在套样式**之后**设置：套样式会连同 numFmtId 一起覆盖，
                # 否则单元格里存的是 Excel 日期序列号（如 45689），显示成数字而非日期。
                ws.cell(row=row, column=1).number_format = "yyyy-mm-dd"
            if label is not None:
                ws.cell(row=row, column=2, value=label)
            ws.cell(row=row, column=3, value=round(float(kwh), ND))
            row += 1


def export(result: BacktestResult, out: Path | None = None,
           cfg: Model2Config = Model2Config()) -> Path:
    out = out or (RESULTS / "result2.xlsx")
    out.parent.mkdir(parents=True, exist_ok=True)
    wb = load_workbook(TEMPLATE)
    write_plan(wb, result)
    write_charge(wb, result)
    write_emergency(wb, result)
    wb.save(out)
    return out


def main() -> None:
    sys.argv = [sys.argv[0], *sys.argv[1:]]
    from backtest import run
    cfg = Model2Config()
    result = run(cfg, verbose=True)
    out = export(result, cfg=cfg)
    print(f"已写出 {out}")


if __name__ == "__main__":
    main()
