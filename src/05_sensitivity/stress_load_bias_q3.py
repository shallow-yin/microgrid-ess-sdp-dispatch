"""负荷预测系统性偏差压力测试（方案3 = 日内滚动修约，engine_q4_3 + 附件4实时电价）。

仅扰动负荷预测 L̂ ← (1+δ)L̂，δ ∈ {-5%, +5%}，对应净负荷 N̂^(δ) = (1+δ)L̂ − Ĝ。
真实世界（实测负荷/光伏/电价）不变、账单按真实发生量核算；超参数（风险分位、动态水位、
因果验收等）全冻结。完整策略（0/6/12/18 修约 + 储能水位更新）为方案3。

实现：不改引擎，monkeypatch question3.load_forecast（偏差），只跑完整策略（其余消融不跑）。
δ=0 基线 = 完整策略 13,569,290.90 元，不重跑。
用法：python -X utf8 stress_load_bias_q3.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
ENGINE = ROOT / "engine_q4_3"
if str(ENGINE) not in sys.path:
    sys.path.insert(0, str(ENGINE))

import question3 as q3          # noqa: E402

BIASES = (-0.05, +0.05)
BASELINE_COST = 13569290.90     # δ=0 基线（完整策略，q3_variable_price_baseline）

_ORIG_LOAD_FORECAST = q3.load_forecast


def run_full_strategy(load, pv, price, reference, release, cfg, w0):
    """只跑「完整策略」：0/6/12/18 修约 + 储能水位更新，返回 (官方期总费用, 紧急电量)。"""
    e = float(cfg.e_initial)
    total = 0.0
    emerg_total = 0.0
    for d in range(365):
        terminal = q3.terminal_value(d, load, pv, price, reference, cfg)
        day_w0 = w0 if d >= 31 else q3.calibrate_weight(load, pv, release, cutoff=d)
        q0 = active = None
        full = {k: np.zeros(144) for k in ("q0", "active", "charge", "discharge", "emerg", "dump", "soc")}
        for hour, next_hour in ((0, 6), (6, 12), (12, 18), (18, 24)):
            s, stop = hour * 6, next_hour * 6
            _, scen0 = q3.make_scenarios(d, hour, load, pv, reference, release, day_w0, cfg)
            scen = scen0
            p = price[d, s:]
            if hour == 0:
                q, _, _ = q3._lp_proposal(scen, p, e, terminal, cfg, None)
                q0 = q.copy(); active = q.copy(); full["q0"][:] = q0
                reserve, _ = q3._policy_replay(q, scen, p, e, terminal, cfg)
            else:
                proposal, _, _ = q3._lp_proposal(scen, p, e, terminal, cfg, q0[s:])
                keep = active[s:].copy(); mid = 0.5 * (keep + proposal)
                winner, _, reserve = q3.score_candidates([keep, proposal, mid], scen, p, e,
                                                          terminal, q0[s:], cfg)
                active[s:] = [keep, proposal, mid][winner]
            sim = q3.simulate(load[d, s:stop] - pv[d, s:stop], active[s:stop],
                              reserve[:stop - s], e, cfg)
            for k in ("charge", "discharge", "emerg", "dump", "soc"):
                full[k][s:stop] = sim[k]
            full["active"][s:stop] = active[s:stop]
            e = sim["e_end"]
        contract = float(np.dot(price[d], full["active"] + 0.5 * np.abs(full["active"] - full["q0"])))
        emerg = float(np.dot(cfg.emergency_multiplier * price[d], full["emerg"]))
        if d >= 31:
            total += contract + emerg
            emerg_total += full["emerg"].sum()
        if (d + 1) % 60 == 0:
            print(f"    day {d + 1}/365  官方累计 {total:,.0f} 元", flush=True)
    return total, emerg_total


def main() -> None:
    cfg = q3.Config()
    dates, load, pv, price, reference, release = q3.load_data(cfg)
    w0 = q3.calibrate_weight(load, pv, release)

    rows = []
    for delta in BIASES:
        def biased(d, load_, reference_, c, offset=0):
            return _ORIG_LOAD_FORECAST(d, load_, reference_, c, offset) * (1.0 + delta)

        q3.load_forecast = biased
        cost, emerg_kwh = run_full_strategy(load, pv, price, reference, release, cfg, w0)
        q3.load_forecast = _ORIG_LOAD_FORECAST

        rows.append(dict(load_bias=delta, total_cost_yuan=round(cost, 2),
                         emergency_kwh=round(emerg_kwh, 1)))
        print(f"δ={delta:+.0%}  完整策略总费用 {cost:,.2f} 元  紧急 {emerg_kwh:,.0f} kWh", flush=True)

    df = pd.DataFrame(rows)
    base_row = dict(load_bias=0.0, total_cost_yuan=BASELINE_COST, emergency_kwh=np.nan)
    df = pd.concat([pd.DataFrame([base_row]), df], ignore_index=True)
    df["vs_baseline_yuan"] = (df.total_cost_yuan - BASELINE_COST).round(2)

    out = ROOT / "results" / "stress_load_bias_q3"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "summary.csv", index=False, encoding="utf-8-sig")
    print("\n" + "=" * 78)
    print("负荷系统性偏差压力测试（方案3 完整策略，334 天，其余全冻结）")
    print("=" * 78)
    print(df.to_string(index=False))
    print(f"\n已写入 {out / 'summary.csv'}")


if __name__ == "__main__":
    main()
