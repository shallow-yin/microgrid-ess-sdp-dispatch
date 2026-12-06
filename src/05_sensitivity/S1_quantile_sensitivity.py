"""S1：风险分位水平敏感性（负荷换成滚动 Ridge，use_ridge_level=True）。

固定其余一切（PV 预测、残差来源、历史窗、DP、结算规则、电价口径），
只扫风险候选的分位 α_q ∈ {0.70, 0.80, 0.90}（全天统一，不分早中晚）。

每个 α_q 用「双候选择优」：点预测候选 + α_q 风险候选，完整 DP + 因果重评选一条，
不强制每天用风险候选，不用无储能评分提前筛参数。

用法：python -X utf8 S1_quantile_sensitivity.py
"""
from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
ENGINE = ROOT / "engine_q4_2"
if str(ENGINE) not in sys.path:
    sys.path.insert(0, str(ENGINE))

from backtest import run          # noqa: E402
from config import Model2Config    # noqa: E402
from data_io import load_all       # noqa: E402

QUANTILES = (0.70, 0.80, 0.90)


def main() -> None:
    cfg = Model2Config()
    data = load_all(cfg)
    rows = []
    for aq in QUANTILES:
        # use_ridge_level=True：负荷水平项换成滚动 Ridge（1400w 基线之上的负荷升级）
        r = run(replace(cfg, quantile_u=aq, use_ridge_level=True), data=data,
                limit=len(data.dates), verbose=False, use_risk_candidate=True)
        rows.append(dict(
            quantile_u=aq,
            total_cost_yuan=round(float(r.total_cost), 2),
            plan_cost_yuan=round(float(sum(d.plan_cost for d in r.days)), 2),
            emergency_cost_yuan=round(float(sum(d.emerg_cost for d in r.days)), 2),
            emergency_kwh=round(float(r.total_emerg_kwh), 1),
            dump_kwh=round(float(sum(d.dump.sum() for d in r.days)), 1),
            end_soc_kwh=round(float(r.e_end), 2),
            risk_candidate_wins=int(r.candidate_wins[1]),
            point_candidate_wins=int(r.candidate_wins[0]),
        ))
        print(f"α_q={aq:.2f}  总费用 {rows[-1]['total_cost_yuan']:,.2f} 元  "
              f"紧急 {rows[-1]['emergency_kwh']:,.0f} kWh  风险候选胜 {rows[-1]['risk_candidate_wins']} 天",
              flush=True)

    df = pd.DataFrame(rows)
    base = float(df.loc[df.quantile_u == 0.80, "total_cost_yuan"].iloc[0])
    df["vs_0.80_saving_yuan"] = (base - df.total_cost_yuan).round(2)
    out = ROOT / "results" / "S1_quantile_sensitivity"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "summary.csv", index=False, encoding="utf-8-sig")
    print("\n" + "=" * 78)
    print("S1 风险分位敏感性（334 天，双候选择优，固定其余一切）")
    print("=" * 78)
    print(df.to_string(index=False))
    print(f"\n已写入 {out / 'summary.csv'}")


if __name__ == "__main__":
    main()
