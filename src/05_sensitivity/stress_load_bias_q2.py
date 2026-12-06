"""负荷预测系统性偏差压力测试（方案2 = 日前锁定/日内静态，engine_q4_2）。

仅在各决策断面对外发布的负荷预测上施加固定比例偏差：L̂ ← (1+δ)L̂，δ ∈ {-5%, +5%}。
对应净负荷预测 N̂^(δ) = (1+δ)L̂ − Ĝ。

实现：不改引擎代码，用 monkeypatch 只在脚本里包一层 FrozenForecaster._load_forecast_kwh，
跑完即恢复。真实世界（实测负荷/光伏/电价）不变，账单按真实发生量核算；超参数
（quantile_u=0.8、use_ridge_level=False、双候选择优等）全冻结。

δ=0 即基线（无扰动），结果已在 newsvendor_battery_ablation 中 = battery_risk 14,149,147 元，不重跑。
用法：python -X utf8 stress_load_bias_q2.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
ENGINE = ROOT / "engine_q4_2"
if str(ENGINE) not in sys.path:
    sys.path.insert(0, str(ENGINE))

import forecast as fc_mod                 # noqa: E402
from backtest import run                  # noqa: E402
from config import Model2Config           # noqa: E402
from data_io import load_all              # noqa: E402

BIASES = (-0.05, +0.05)
BASELINE_COST = 14149146.67                # δ=0 基线（newsvendor_battery_ablation 的 battery_risk）

_ORIG_LOAD = fc_mod.FrozenForecaster._load_forecast_kwh


def run_with_bias(cfg, data, delta: float):
    """monkeypatch 负荷预测函数放大 (1+δ)，跑完恢复。"""
    def biased(self, target, history_end, base_total=None, base_type=None):
        return _ORIG_LOAD(self, target, history_end, base_total, base_type) * (1.0 + delta)

    fc_mod.FrozenForecaster._load_forecast_kwh = biased
    try:
        return run(cfg, data=data, limit=len(data.dates),
                   verbose=False, use_risk_candidate=True)
    finally:
        fc_mod.FrozenForecaster._load_forecast_kwh = _ORIG_LOAD


def main() -> None:
    cfg = Model2Config()
    data = load_all(cfg)
    rows = []
    for delta in BIASES:
        r = run_with_bias(cfg, data, delta)
        rows.append(dict(
            load_bias=delta,
            total_cost_yuan=round(float(r.total_cost), 2),
            plan_cost_yuan=round(float(sum(d.plan_cost for d in r.days)), 2),
            emergency_cost_yuan=round(float(sum(d.emerg_cost for d in r.days)), 2),
            emergency_kwh=round(float(r.total_emerg_kwh), 1),
            dump_kwh=round(float(sum(d.dump.sum() for d in r.days)), 1),
        ))
        print(f"δ={delta:+.0%}  总费用 {rows[-1]['total_cost_yuan']:,.2f} 元  "
              f"紧急 {rows[-1]['emergency_kwh']:,.0f} kWh", flush=True)

    df = pd.DataFrame(rows)
    base_row = dict(load_bias=0.0, total_cost_yuan=BASELINE_COST,
                    plan_cost_yuan=None, emergency_cost_yuan=None,
                    emergency_kwh=None, dump_kwh=None)
    df = pd.concat([pd.DataFrame([base_row]), df], ignore_index=True)
    df["vs_baseline_yuan"] = (df.total_cost_yuan - BASELINE_COST).round(2)

    out = ROOT / "results" / "stress_load_bias_q2"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "summary.csv", index=False, encoding="utf-8-sig")
    print("\n" + "=" * 78)
    print("负荷系统性偏差压力测试（方案2，334 天，双候选择优，其余全冻结）")
    print("=" * 78)
    print(df.to_string(index=False))
    print(f"\n已写入 {out / 'summary.csv'}")


if __name__ == "__main__":
    main()
