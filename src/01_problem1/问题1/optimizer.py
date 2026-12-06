from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd
import pulp

from config import ModelConfig


@dataclass
class Solution:
    kind: str
    status: str
    objective: float
    table: pd.DataFrame
    max_residual: float
    simultaneous_periods: list[int]


def solve_dispatch(data: pd.DataFrame, config: ModelConfig, milp: bool = True) -> Solution:
    n = len(data)
    model = pulp.LpProblem("microgrid_dispatch", pulp.LpMinimize)
    buy = pulp.LpVariable.dicts("P_buy", range(n), lowBound=0)
    ch = pulp.LpVariable.dicts("P_ch", range(n), lowBound=0, upBound=config.p_max_kw)
    dis = pulp.LpVariable.dicts("P_dis", range(n), lowBound=0, upBound=config.p_max_kw)
    energy = pulp.LpVariable.dicts("E", range(n + 1), lowBound=config.e_min_kwh, upBound=config.e_max_kwh)
    if milp:
        mode = pulp.LpVariable.dicts("u", range(n), cat=pulp.LpBinary)
    else:
        mode = None
    model += pulp.lpSum(float(data.iloc[t]["电价(元/kWh)"]) * config.dt_h * buy[t] for t in range(n))
    model += energy[0] == config.e_initial_kwh
    model += energy[n] == config.e_final_kwh
    for t in range(n):
        load = float(data.iloc[t]["负荷(kW)"])
        pv = float(data.iloc[t]["光伏(kW)"])
        model += buy[t] + pv + dis[t] >= load + ch[t], f"power_{t}"
        model += energy[t + 1] == energy[t] + config.dt_h * (config.eta_ch * ch[t] - dis[t] / config.eta_dis), f"soc_{t}"
        if mode is not None:
            model += ch[t] <= config.p_max_kw * mode[t]
            model += dis[t] <= config.p_max_kw * (1 - mode[t])
    solver = pulp.HiGHS(mip=milp, msg=False, gapRel=config.mip_gap if milp else None)
    model.solve(solver)
    status = pulp.LpStatus[model.status]
    if status != "Optimal":
        raise RuntimeError(f"{('MILP' if milp else 'LP')} 求解未达到 Optimal，状态={status}。模型可能不可行或求解器异常。")
    rows = []
    simultaneous = []
    for t in range(n):
        b, c, d, e0, e1 = (pulp.value(x) or 0.0 for x in (buy[t], ch[t], dis[t], energy[t], energy[t + 1]))
        pv = float(data.iloc[t]["光伏(kW)"])
        load = float(data.iloc[t]["负荷(kW)"])
        curtail = b + pv + d - load - c
        if c > config.tolerance and d > config.tolerance:
            simultaneous.append(t + 1)
        rows.append({
            "时间": data.iloc[t]["时间"], "电价(元/kWh)": data.iloc[t]["电价(元/kWh)"],
            "负荷(kW)": load, "光伏(kW)": pv, "购电(kW)": b, "充电(kW)": c,
            "放电(kW)": d, "SOC起始(kWh)": e0, "SOC(kWh)": e1,
            "弃光(kW)": max(0.0, curtail), "平衡剩余(kW)": curtail,
            "运行状态": "充电" if c > config.tolerance else ("放电" if d > config.tolerance else "静置"),
        })
    table = pd.DataFrame(rows)
    power_res = np.abs(table["购电(kW)"] + table["光伏(kW)"] + table["放电(kW)"] - table["负荷(kW)"] - table["充电(kW)"] - table["平衡剩余(kW)"])
    soc_res = np.abs(table["SOC(kWh)"] - table["SOC起始(kWh)"] - config.dt_h * (config.eta_ch * table["充电(kW)"] - table["放电(kW)"] / config.eta_dis))
    max_residual = float(max(power_res.max(), soc_res.max(), abs(table.iloc[0]["SOC起始(kWh)"] - config.e_initial_kwh), abs(table.iloc[-1]["SOC(kWh)"] - config.e_final_kwh)))
    return Solution("MILP" if milp else "LP", status, float(pulp.value(model.objective)), table, max_residual, simultaneous)


def baseline(data: pd.DataFrame, config: ModelConfig) -> pd.DataFrame:
    out = data.copy()
    out["购电(kW)"] = np.maximum(out["负荷(kW)"] - out["光伏(kW)"], 0.0)
    out["弃光(kW)"] = np.maximum(out["光伏(kW)"] - out["负荷(kW)"], 0.0)
    out["充电(kW)"] = 0.0
    out["放电(kW)"] = 0.0
    return out

