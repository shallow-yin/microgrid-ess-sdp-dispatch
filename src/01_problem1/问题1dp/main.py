from __future__ import annotations
import argparse
import os
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from dp_model import solve_dp
from data_io import load_input
from optimizer import solve_dispatch
from config import ModelConfig


def main():
    here = Path(__file__).resolve().parent; ap = argparse.ArgumentParser()
    default_input = Path(os.environ.get(
        "CUMCM_Q1_INPUT", here.parents[2] / "2026数学建模" / "2026C题" / "附件" / "附件1.xlsx"))
    ap.add_argument("--input", type=Path, default=default_input)
    ap.add_argument("--output", type=Path, default=here / "results"); a = ap.parse_args()
    cfg = ModelConfig(); inp = load_input(here.parent, a.input.resolve()); funcs, table = solve_dp(inp.frame, cfg)
    a.output.mkdir(parents=True, exist_ok=True); table.to_csv(a.output / "问题一DP调度结果.csv", index=False, encoding="utf-8-sig")
    milp = solve_dispatch(inp.frame, cfg, milp=True)
    total = table["费用(元)"].sum(); mcost = milp.objective
    seg_counts = [len(f.segments) for f in funcs[1:-1]]
    summary = pd.DataFrame([{"DP费用(元)": total, "MILP费用(元)": mcost, "费用差(元)": total - mcost, "DP最大段数": max(seg_counts), "DP累计段数": sum(seg_counts), "DP末端SOC(kWh)": table.iloc[-1]["SOC(kWh)"], "DP与MILP最大SOC差(kWh)": max(abs(table["SOC(kWh)"].to_numpy() - milp.table["SOC(kWh)"].to_numpy()))}])
    summary.to_excel(a.output / "问题一DP结果汇总.xlsx", index=False)
    with pd.ExcelWriter(a.output / "问题一DP完整结果.xlsx", engine="openpyxl") as w:
        table.to_excel(w, sheet_name="DP调度", index=False); summary.to_excel(w, sheet_name="汇总", index=False)
        pd.DataFrame({"时刻": range(1, len(seg_counts) + 1), "价值函数段数": seg_counts}).to_excel(w, sheet_name="段数统计", index=False)
    from reporting import _set_time_axis, _style_axis, SONGTI, PALETTE
    plt.rcParams.update({'font.family': 'Times New Roman', 'axes.unicode_minus': False})
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    for frame, label, color, ls in [(table, 'DP', PALETTE[0], '-'), (milp.table, 'MILP', PALETTE[6], '--')]:
        ax.plot(range(len(frame)+1), [cfg.e_initial_kwh]+frame['SOC(kWh)'].tolist(), label=label, color=color, ls=ls, lw=2)
    _set_time_axis(ax); _style_axis(ax)
    ax.set_ylabel('储电量（kWh）', fontproperties=SONGTI, fontsize=12)
    ax.legend(frameon=False); fig.tight_layout()
    fig.savefig(a.output / '问题一DP与MILP_SOC.png', dpi=300, bbox_inches='tight', facecolor='white'); plt.close(fig)
    print(summary.to_string(index=False)); print(f"价值函数最大段数={max(seg_counts)}，累计段数={sum(seg_counts)}")


if __name__ == "__main__": main()
