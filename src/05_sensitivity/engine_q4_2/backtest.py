"""日内因果控制律 + 逐日滚动回测主循环。

合并了原来的 control.py（保留水位控制律、结算、紧急购电事件合并）与 backtest.py
（逐日主循环）。前者回答"给定计划怎么执行"，后者回答"每天怎么定计划并把它执行掉"。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

import dp_model
from config import BLOCKS, Model2Config
from data_io import Data2, day_index, load_all
from forecast import FrozenForecaster, build_state_model


# ══════════════════════════════════════════════════════════════════════════════
# 1、日内因果控制律与结算（原 control.py）
# ══════════════════════════════════════════════════════════════════════════════
# 日内因果控制律（严格抗前视）。
#
# 现场只需三样东西：当前时段实测净负荷、日前已冻结的计划购电量、以及由 DP 预先算出
# 的动态保留水位 R_t(k)。决策一律用**实测连续量** r_t 核算电量平衡，离散状态 k_t 只用于
# 索引未来价值分布，因此不存在“用离散代表值替代当前实际量”的偏差。
#
#     D_t = min{ [r_t]^+, S, η·[E_{t-1} − R_t(k_t)]^+ }      （缺电时放电，不放空到低于水位）
#     C_t = min{ [−r_t]^+, S, (E_max − E_{t-1})/η }          （富余时充电，不超容量）
#     b_t = [r_t − D_t]^+,  U_t = [−r_t − C_t]^+,  E_t = E_{t-1} + ηC_t − D_t/η




def simulate_day(q: np.ndarray, reserves: np.ndarray, n_real: np.ndarray,
                 k_seq: np.ndarray, e0: float,
                 cfg: Model2Config = Model2Config()) -> dict:
    """给定采购计划与保留水位，在一条实际（或情景）净负荷轨迹上逐时段因果推进。"""
    T = len(q)
    soc = np.zeros(T)
    charge = np.zeros(T)          # 交流侧充电量 C_t
    discharge = np.zeros(T)        # 交流侧放电量 D_t
    emerg = np.zeros(T)            # 紧急购电量 b_t
    dump = np.zeros(T)             # 未能消纳的富余电量 U_t
    e = float(e0)
    for t in range(T):
        r = float(n_real[t]) - float(q[t])
        reserve = float(reserves[t, int(k_seq[t]) - 1])
        dis = min(max(r, 0.0), cfg.step_kwh, cfg.eta_dis * max(e - reserve, 0.0))
        chg = min(max(-r, 0.0), cfg.step_kwh, (cfg.e_max_kwh - e) / cfg.eta_ch)
        emerg[t] = max(r - dis, 0.0)
        dump[t] = max(-r - chg, 0.0)
        charge[t], discharge[t] = chg, dis
        e = e + cfg.eta_ch * chg - dis / cfg.eta_dis
        e = min(max(e, cfg.e_min_kwh), cfg.e_max_kwh)      # 仅吸收舍入误差
        soc[t] = e
    return {"q": q, "charge": charge, "discharge": discharge, "emerg": emerg,
            "dump": dump, "soc": soc, "e_end": float(soc[-1])}


def settlement(q: np.ndarray, price: np.ndarray, emerg: np.ndarray,
               cfg: Model2Config = Model2Config()) -> dict:
    """纯现金流实际结算：计划购电按 c_t 结算，紧急购电按 5c_t 结算。"""
    plan_cost = float((price * q).sum())
    emerg_cost = float((cfg.penalty * price * emerg).sum())
    return {"plan_kwh": float(q.sum()), "plan_cost": plan_cost,
            "emerg_kwh": float(emerg.sum()), "emerg_cost": emerg_cost,
            "total_cost": plan_cost + emerg_cost}


def format_clock(minutes: int) -> str:
    """分钟数 → 与附件同风格的时刻标签（0:00+1 表示次日 0:00）。"""
    if minutes == 1440:
        return "0:00+1"
    if minutes > 1440:
        return f"{minutes // 60 - 24}:{minutes % 60:02d}+1"
    return f"{minutes // 60}:{minutes % 60:02d}"


def merge_events(mask: np.ndarray, values: np.ndarray,
                 cfg: Model2Config = Model2Config()) -> list[tuple[str, float]]:
    """把连续时段的紧急购电合并成 (时间段, 购电量) 事件列表，形如表4 示例。"""
    step = int(round(cfg.dt_h * 60))
    out: list[tuple[str, float]] = []
    t = 0
    T = len(mask)
    while t < T:
        if mask[t] and values[t] > cfg.tol:
            start = t
            total = 0.0
            while t < T and mask[t] and values[t] > cfg.tol:
                total += float(values[t])
                t += 1
            label = f"{format_clock(start * step)}-{format_clock(t * step)}"
            out.append((label, total))
        else:
            t += 1
    return out


# ══════════════════════════════════════════════════════════════════════════════
# 2、逐日滚动回测主循环（原 backtest.py）
# ══════════════════════════════════════════════════════════════════════════════
# 逐日滚动回测引擎（因果闭环）。
#
# 每日流程（全部只用当日 0:00 及以前的信息）：
#     1. 发布并冻结当日净负荷预测 n̂_d，预估次日曲线求跨日终端残值 H_d；
#     2. 用最近 M ≤ 30 天的历史残差建三状态模型与转移核；
#     3. 生成两条采购候选（点预测基准、经验 80% 分位基准），候选均在真实日初库存与 H_d 下构建；
#     4. 全景因果重评：每条候选重算条件价值函数 → 保留水位 → 在 M 条历史情景中逐日因果仿真打分；
#     5. 取经验费用最低者为当日锁定计划；
#     6. 在当日**实际**供需上运行同一套控制律，得实际结算账单与次日继承库存。
#
# 1 月为冷启动预热期（无历史，预测退化为同刻均值），2 月 1 日起进入正式回测，
# 储能状态按 E_{d+1,0} = E_{d,144} 无缝继承。




@dataclass
class DayRecord:
    date: pd.Timestamp
    winner: int
    score: tuple[float, ...]
    e0: float
    q: np.ndarray
    charge: np.ndarray          # 交流侧逐时段充电量
    discharge: np.ndarray
    emerg: np.ndarray
    dump: np.ndarray
    soc: np.ndarray
    blocks_charge: np.ndarray   # 六个 4 小时块
    blocks_discharge: np.ndarray
    events: list[tuple[str, float]]
    plan_cost: float
    emerg_cost: float
    total_cost: float
    e_end: float


@dataclass
class BacktestResult:
    cfg: Model2Config
    price: np.ndarray
    days: list[DayRecord] = field(default_factory=list)
    h_list: list = field(default_factory=list)
    candidate_wins: np.ndarray = field(default_factory=lambda: np.zeros(2, dtype=int))
    baseline_cost: float = 0.0
    baseline_emerg_kwh: float = 0.0
    value_error: float = 0.0      # 折点剪枝累计 sup 范数误差（元），用于报告精度

    # —— 汇总指标
    @property
    def total_cost(self) -> float:
        return float(sum(d.total_cost for d in self.days))

    @property
    def total_plan_cost(self) -> float:
        return float(sum(d.plan_cost for d in self.days))

    @property
    def total_emerg_cost(self) -> float:
        return float(sum(d.emerg_cost for d in self.days))

    @property
    def total_emerg_kwh(self) -> float:
        return float(sum(d.emerg.sum() for d in self.days))

    @property
    def total_dump_kwh(self) -> float:
        return float(sum(d.dump.sum() for d in self.days))

    @property
    def e_end(self) -> float:
        return float(self.days[-1].e_end) if self.days else 0.0

    def standardised_cost(self) -> tuple[float, float]:
        """年末库存标准化：C_std = ΣC_actual + H̄(E_end) − H̄(6000)。"""
        h_bar = dp_model.average_terminal(self.h_list, self.cfg)
        base = h_bar.eval(self.cfg.e_initial_kwh)
        return self.total_cost + h_bar.eval(self.e_end) - base, base

    def summary(self) -> pd.DataFrame:
        rows = [{
            "项": "回测天数", "值": len(self.days),
        }, {
            "项": "总购电费用(元)", "值": self.total_cost,
        }, {
            "项": "其中 计划购电费(元)", "值": self.total_plan_cost,
        }, {
            "项": "其中 紧急购电费(元)", "值": self.total_emerg_cost,
        }, {
            "项": "紧急购电量(kWh)", "值": self.total_emerg_kwh,
        }, {
            "项": "弃电量(kWh)", "值": self.total_dump_kwh,
        }, {
            "项": "无储能基准费用(元)", "值": self.baseline_cost,
        }, {
            "项": "相对基准节省(元)", "值": self.baseline_cost - self.total_cost,
        }, {
            "项": "相对基准节省比例", "值": (self.baseline_cost - self.total_cost) / self.baseline_cost,
        }, {
            "项": "候选0(点预测)胜出天数", "值": int(self.candidate_wins[0]),
        }, {
            "项": "候选1(80%分位)胜出天数", "值": int(self.candidate_wins[1]),
        }, {
            "项": "年末库存 E_end(kWh)", "值": self.e_end,
        }, {
            "项": "折点剪枝累计误差(元)", "值": self.value_error,
        }]
        return pd.DataFrame(rows)


def _blocks(values: np.ndarray, cfg: Model2Config) -> np.ndarray:
    per_block = (cfg.n_slots // len(BLOCKS))
    return np.array([float(values[i * per_block:(i + 1) * per_block].sum())
                     for i in range(len(BLOCKS))])


def run(cfg: Model2Config = Model2Config(), data: Data2 | None = None,
        limit: int | None = None, verbose: bool = True,
        use_risk_candidate: bool = True, price_mode: str = "realized",
        terminal_mode: str = "dp") -> BacktestResult:
    data = data if data is not None else load_all(cfg)
    price = data.price
    net = data.net_kwh
    forecaster = FrozenForecaster(net, cfg, data.load_kw, data.pv_kw)
    back_start = day_index(data.dates, cfg.backtest_start)
    last = len(net) if limit is None else min(len(net), limit)

    # —— 可选：日前价格预测（price_action / value_proxy 实验），默认用真实价（完美预知）
    pfc = None
    if price_mode != "realized" or terminal_mode == "dynamic":
        from price_forecast import PriceForecaster
        pfc = PriceForecaster(price, data.load_kw * cfg.dt_h, data.pv_kw * cfg.dt_h,
                              cfg, mode=price_mode if price_mode != "realized" else "ridge")

    result = BacktestResult(cfg=cfg, price=price)
    e0 = cfg.e_initial_kwh
    value_model = None

    for d in range(last):
        if pfc is not None:
            if d == cfg.price_calibrate_to:
                if terminal_mode == "dynamic":
                    from value_model import train_value_model
                    value_model, _ = train_value_model(cfg.calibrate_from,
                                                       cfg.price_calibrate_to,
                                                       pfc, forecaster, data, cfg)
                pfc.calibrate()                       # 1 月末冻结价格残差模型
            p_day = price[d] if price_mode == "realized" else pfc.predict(d)
            p_next = (price[min(d + 1, last - 1)] if price_mode == "realized"
                      else pfc.predict(min(d + 1, last - 1)))
        else:
            p_day = price[d]                          # 当日实时波动电价 (144,)
            p_next = price[min(d + 1, last - 1)]      # 次日实时电价，跨日终端残值用
        hat = forecaster.issue(d)
        hat_next = forecaster.issue_next(d)
        if terminal_mode == "dynamic" and d >= cfg.price_calibrate_to:
            from value_model import predict_nu, value_features, linear_terminal
            nu = predict_nu(value_model, value_features(d, pfc, forecaster, data))
            h_y = linear_terminal(nu, cfg)
            h_e = h_y.reflect()
        else:
            h_e, h_y = dp_model.next_day_terminal(hat_next, p_next, cfg)
        # 情景库只取正式预测制度下已成熟的历史日，最多保留最近 30 条。
        library_start = max(cfg.mature_forecast_start, d - cfg.max_history_days)
        library = forecaster.residual_matrix(range(library_start, d))
        sm = build_state_model(hat, library, cfg)

        candidates = [dp_model.candidate_plan(hat, p_day, h_y, e0, cfg)[0]]
        if use_risk_candidate:
            risk_q = dp_model.candidate_plan(hat + sm.q_u, p_day, h_y, e0, cfg)[0]
            if not np.allclose(risk_q, candidates[0], rtol=0.0, atol=cfg.tol):
                candidates.append(risk_q)
        # —— 全景因果重评：每条候选重算条件价值函数，在 M 条历史情景中仿真打分
        scores, solved = [], []
        for q in candidates:
            value = dp_model.solve_fixed_q(hat, p_day, sm.m, sm.P, q, h_y, cfg)
            reserves = dp_model.reserve_levels(value, p_day, cfg)
            result.value_error += value.error
            total = 0.0
            for w in range(sm.scen.shape[0]):
                sim = simulate_day(q, reserves, sm.scen[w], sm.states[w], e0, cfg)
                total += cfg.penalty * float((p_day * sim["emerg"]).sum()) + h_e.eval(sim["e_end"])
            scores.append(float((p_day * q).sum()) + total / sm.scen.shape[0])
            solved.append((value, reserves))

        winner = int(np.argmin(scores))
        q_star = candidates[winner]
        _, reserves = solved[winner]

        # —— 实际供需上运行同一套控制律
        residual = forecaster.frozen_residual(d)
        k_seq = sm.state_of(residual) if residual is not None else np.ones(cfg.n_slots, dtype=int)
        sim = simulate_day(q_star, reserves, net[d], k_seq, e0, cfg)
        pay = settlement(q_star, price[d], sim["emerg"], cfg)

        score_record = tuple(scores) + (float(scores[-1]),) * max(0, 2 - len(scores))
        record = DayRecord(
            date=data.dates[d], winner=winner, score=score_record, e0=e0,
            q=q_star, charge=sim["charge"], discharge=sim["discharge"],
            emerg=sim["emerg"], dump=sim["dump"], soc=sim["soc"],
            blocks_charge=_blocks(sim["charge"], cfg),
            blocks_discharge=_blocks(sim["discharge"], cfg),
            events=merge_events(sim["emerg"] > cfg.tol, sim["emerg"], cfg),
            plan_cost=pay["plan_cost"], emerg_cost=pay["emerg_cost"],
            total_cost=pay["total_cost"], e_end=sim["e_end"])
        e0 = sim["e_end"]

        if d >= back_start:
            result.days.append(record)
            result.h_list.append(h_e)
            result.candidate_wins[min(winner, 1)] += 1
            base_q = np.maximum(hat, 0.0)                    # 非售电约束：日前购电非负下截断
            base_emerg = np.maximum(net[d] - base_q, 0.0)
            result.baseline_cost += float((price[d] * base_q).sum()
                                          + cfg.penalty * (price[d] * base_emerg).sum())
            result.baseline_emerg_kwh += float(base_emerg.sum())

        if verbose and (d + 1) % 30 == 0:
            tag = "预热" if d < back_start else "回测"
            print(f"  [{tag}] {data.dates[d].date()}  累计费用 {result.total_cost:,.2f} 元  "
                  f"E={e0:,.1f} kWh")

    return result


def daily_frame(result: BacktestResult) -> pd.DataFrame:
    rows = []
    for r in result.days:
        rows.append({
            "日期": r.date.date(), "胜出候选": r.winner,
            "候选0评分(元)": r.score[0], "候选1评分(元)": r.score[1],
            "日初库存(kWh)": r.e0, "日末库存(kWh)": r.e_end,
            "计划购电量(kWh)": float(r.q.sum()),
            "充电量(kWh)": float(r.charge.sum()), "放电量(kWh)": float(r.discharge.sum()),
            "紧急购电量(kWh)": float(r.emerg.sum()), "弃电量(kWh)": float(r.dump.sum()),
            "计划购电费(元)": r.plan_cost, "紧急购电费(元)": r.emerg_cost,
            "当日费用(元)": r.total_cost,
            "SOC最低(kWh)": float(r.soc.min()), "SOC最高(kWh)": float(r.soc.max()),
        })
    return pd.DataFrame(rows)
