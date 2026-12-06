"""2026 C 题问题三：独立的滚动预报、情景 LP 与网格 DP 因果回测。

不导入问题二代码。输入为项目已经确认的 10 min 建模表和附件 3 发布长表。
"""
from __future__ import annotations

import argparse
import json
import time
import os
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.sparse import coo_matrix


HERE = Path(__file__).resolve().parent
DESKTOP = HERE.parents[1]
Q3_ROOT = Path(os.environ.get("CUMCM_Q3_ROOT", DESKTOP / "2026数学建模" / "2026C题_问题34编程skill"))
DATA = Q3_ROOT / "data"
TEMPLATE = Q3_ROOT / "result模板" / "result3.xlsx"
OUT = HERE / "results"


@dataclass(frozen=True)
class Config:
    eta: float = 0.9
    e_min: float = 1200.0
    e_max: float = 10800.0
    e_initial: float = 6000.0
    step: float = 5000.0 / 6.0
    emergency_multiplier: float = 5.0
    history_days: int = 30
    load_switch_days: int = 35
    load_shape_days: int = 3
    grid_points: int = 49
    lp_time_limit_s: float = 120.0
    tol: float = 1e-6


def _read_csv(path: Path) -> pd.DataFrame:
    # 已确认主表为 GBK，而附件 3 长表为 UTF-8；不改变源数据。
    encoding = "gbk" if path.name == "model_input_10min.csv" else "utf-8-sig"
    return pd.read_csv(path, encoding=encoding)


def load_data(cfg: Config):
    m = _read_csv(DATA / "model_input_10min.csv")
    f = _read_csv(DATA / "附件3_预报长表.csv")
    assert m.shape == (365 * 144, 18) and not m.duplicated(["date", "slot"]).any()
    assert set(m["slot"]) == set(range(144)) and not m.isna().any().any()
    dates = pd.DatetimeIndex(pd.to_datetime(m["date"].drop_duplicates()))
    def matrix(col):
        return m[col].to_numpy(float).reshape(365, 144)
    load = matrix("负载_kWh")
    pv = matrix("光伏实际_kWh")
    price = matrix("电价_固定")
    reference_load = matrix("负载_单日_kWh")[0]
    assert np.all(price > 0) and np.all(load >= 0) and np.all(pv >= 0)
    assert np.max(np.abs(price - price[0])) < 1e-9
    assert f.shape == (365 * 4 * 24, 4)
    release: dict[tuple[int, int], np.ndarray] = {}
    date_index = {v.date(): i for i, v in enumerate(dates)}
    for (day, hour), g in f.groupby(["发布日期", "发布时刻小时"], sort=False):
        d = date_index[pd.Timestamp(day).date()]
        g = g.sort_values("提前小时")
        assert g["提前小时"].tolist() == list(range(1, 25))
        release[(d, int(hour))] = g["光伏预报_kW"].to_numpy(float) / 6.0
    assert len(release) == 365 * 4
    return dates, load, pv, price, reference_load, release


def load_forecast(d: int, load: np.ndarray, reference: np.ndarray, cfg: Config,
                  offset: int = 0) -> np.ndarray:
    """日电量水平 × 最近 3 个同类型日归一化形状；只用目标日前已实现日。"""
    target = d + offset
    assert target >= 0
    known = d  # 当前 d 日 0:00，实际只到 d-1 日；预测次日亦如此
    if known == 0:
        return reference.copy()
    low = lambda x: (x + 2) % 7 in (4, 5)
    # 2025-01-01 是周三：dayofweek=(d+2)%7；周五/周六为低类型。
    k = 0 if low(target) else 1
    last = known - 1
    last_k = 0 if low(last) else 1
    level = float(load[last].sum())
    if k != last_k:
        lo = max(1, known - cfg.load_switch_days)
        changes = []
        for j in range(lo, known):
            kj = 0 if low(j) else 1
            kp = 0 if low(j - 1) else 1
            if kj != kp and load[j].sum() > 0 and load[j - 1].sum() > 0:
                changes.append(np.log(load[j].sum() / load[j - 1].sum()) / (kj - kp))
        beta = float(np.median(changes)) if changes else 0.0
        level *= float(np.exp(beta * (k - last_k)))
    same = [j for j in range(known - 1, -1, -1) if (0 if low(j) else 1) == k]
    days = same[:cfg.load_shape_days]
    if not days:
        days = list(range(max(0, known - cfg.load_shape_days), known))
    shape = load[days].sum(axis=0)
    return level * shape / max(float(shape.sum()), 1e-12)


def batch_pv(d: int, hour: int, release: dict, pv: np.ndarray) -> np.ndarray:
    """同一发布批次未来 24 h 整点值插值，不借用下一发布批次。"""
    hourly = release[(d, hour)]
    # 发布时刻本身无预测；日内采用最后一个已完成区间的实测为锚，0:00 用零夜间锚。
    anchor = float(pv[d, hour * 6 - 1]) if hour else (float(pv[d - 1, -1]) if d else 0.0)
    xp = np.arange(25, dtype=float) * 6
    yp = np.r_[anchor, hourly]
    return np.maximum(np.interp(np.arange(144, dtype=float), xp, yp), 0.0)


def historical_pv(d: int, pv: np.ndarray) -> np.ndarray:
    if d == 0:
        return np.zeros(144)
    return np.maximum(pv[max(0, d - 7):d].mean(axis=0), 0.0)


def calibrate_weight(load: np.ndarray, pv: np.ndarray, release: dict,
                     cutoff: int = 31) -> float:
    """只用日期索引 < cutoff 的已实现日；cutoff=31 即完整1月标定。"""
    official, historical, actual = [], [], []
    for d in range(1, min(cutoff,31)):
        official.append(batch_pv(d, 0, release, pv))
        historical.append(historical_pv(d, pv))
        actual.append(pv[d])
    if not official:
        return 1.0
    f, h, y = map(np.concatenate, (official, historical, actual))
    delta = f - h
    return float(np.clip(np.dot(delta, y - h) / max(np.dot(delta, delta), 1e-12), 0, 1))


def forecast_pv(d: int, hour: int, release: dict, pv: np.ndarray,
                w0: float) -> np.ndarray:
    official = batch_pv(d, hour, release, pv)
    return w0 * official + (1 - w0) * historical_pv(d, pv) if hour == 0 else official


def make_scenarios(d: int, hour: int, load: np.ndarray, pv: np.ndarray,
                   reference: np.ndarray, release: dict, w0: float, cfg: Config):
    """每个历史日的负荷/光伏误差成对抽取，且目标日 j<d。"""
    s = hour * 6
    lh = load_forecast(d, load, reference, cfg)
    gh = forecast_pv(d, hour, release, pv, w0)
    days = list(range(max(0, d - cfg.history_days), d))
    if not days:
        return lh[s:] - gh[:144-s], np.maximum(lh[s:], 0)[None, :] - gh[:144-s][None, :]
    lrows, grows = [], []
    for j in days:
        lj = load_forecast(j, load, reference, cfg)
        gj = forecast_pv(j, hour, release, pv, w0)
        lrows.append(np.maximum(lh[s:] + load[j, s:] - lj[s:], 0.0))
        grows.append(np.maximum(gh[:144-s] + pv[j, s:] - gj[:144-s], 0.0))
    return lh[s:] - gh[:144-s], np.stack(lrows) - np.stack(grows)


def _transition(cfg: Config):
    e = np.linspace(cfg.e_min, cfg.e_max, cfg.grid_points)
    delta = e[None, :] - e[:, None]
    ch = np.maximum(delta, 0) / cfg.eta
    dis = np.maximum(-delta, 0) * cfg.eta
    feasible = (ch <= cfg.step + cfg.tol) & (dis <= cfg.step + cfg.tol)
    return e, ch, dis, feasible


def grid_dp(net: np.ndarray, price: np.ndarray, terminal: np.ndarray,
            cfg: Config) -> np.ndarray:
    """值函数在库存网格表示，动作端点连续插值，不将充放电量量化。"""
    e=np.linspace(cfg.e_min,cfg.e_max,cfg.grid_points)
    ej=e[None,:]
    ei=e[:,None]
    v = np.empty((len(net) + 1, len(e)))
    v[-1] = terminal
    for t in range(len(net) - 1, -1, -1):
        r = float(net[t])
        if r>=0:
            lower=np.maximum(cfg.e_min,e-min(cfg.step,r)/cfg.eta)
            feasible=(ej>=lower[:,None]-cfg.tol)&(ej<=ei+cfg.tol)
            cost=cfg.emergency_multiplier*price[t]*np.maximum(r+cfg.eta*(ej-ei),0)
            at_knots=np.min(np.where(feasible,cost+v[t+1][None,:],np.inf),axis=1)
            at_lower=(cfg.emergency_multiplier*price[t]*
                      np.maximum(r+cfg.eta*(lower-e),0)+np.interp(lower,e,v[t+1]))
            v[t]=np.minimum(at_knots,at_lower)
        else:
            upper=np.minimum(cfg.e_max,e+cfg.eta*min(cfg.step,-r))
            feasible=(ej>=ei-cfg.tol)&(ej<=upper[:,None]+cfg.tol)
            at_knots=np.min(np.where(feasible,v[t+1][None,:],np.inf),axis=1)
            v[t]=np.minimum(at_knots,np.interp(upper,e,v[t+1]))
    return v


def terminal_value(d: int, load: np.ndarray, pv: np.ndarray, price: np.ndarray,
                   reference: np.ndarray, cfg: Config) -> np.ndarray:
    """次日确定性库存价值函数；次日光伏仅取已经实现的历史同刻均值。"""
    lh = load_forecast(d, load, reference, cfg, offset=1)
    gh = historical_pv(d, pv)
    net = lh - gh
    e=np.linspace(cfg.e_min,cfg.e_max,cfg.grid_points)
    ej=e[None,:]
    ei=e[:,None]
    lower=np.maximum(cfg.e_min,e-cfg.step/cfg.eta)
    upper=np.minimum(cfg.e_max,e+cfg.eta*cfg.step)
    feasible=(ej>=lower[:,None]-cfg.tol)&(ej<=upper[:,None]+cfg.tol)
    v = np.zeros(len(e))
    # 次日可按预测确定性采购；无紧急购电，边际成本 c_t [N+充-放]^+。
    for t in range(143, -1, -1):
        n=float(net[t]); p=float(price[d,t])
        delta=ej-ei
        stage=p*np.maximum(n+np.where(delta>=0,delta/cfg.eta,cfg.eta*delta),0)
        at_knots=np.min(np.where(feasible,stage+v[None,:],np.inf),axis=1)
        def candidate(y):
            change=y-e
            return p*np.maximum(n+np.where(change>=0,change/cfg.eta,cfg.eta*change),0)+np.interp(y,e,v)
        kink=e+(-n/cfg.eta if n>=0 else -cfg.eta*n)
        kink=np.minimum(np.maximum(kink,lower),upper)
        v=np.minimum.reduce((at_knots,candidate(lower),candidate(upper),candidate(kink)))
    return v - np.interp(cfg.e_initial, e, v)


def _lp_proposal(net_scen: np.ndarray, price: np.ndarray, e0: float,
                 terminal: np.ndarray, cfg: Config, q0: np.ndarray | None):
    """共享采购 + 情景前视追索 LP；终端网格凸包用割平面表示。"""
    M, T = net_scen.shape
    E, _, _, _ = _transition(cfg)
    # a, delta+, delta-; then per scenario b,C,D,U,E_1..E_T,z
    nbase = 3 * T
    block = 5 * T + 1
    N = nbase + M * block
    obj = np.zeros(N)
    obj[:T] = price
    if q0 is not None:
        obj[T:3*T] = np.tile(0.5 * price, 2)
    rows, cols, vals = [], [], []
    ub = []; eq = []
    def add(idx, coeff, rhs, kind):
        dest = eq if kind == "eq" else ub
        k = len(dest)
        dest.append(float(rhs))
        offset = 0 if kind == "eq" else 0
        for i, c in zip(idx, coeff):
            if c:
                rows.append((kind, k)); cols.append(int(i)); vals.append(float(c))
    bounds = [(0, None)] * T + ([(0, None)] * (2*T))
    if q0 is None:
        bounds[T:3*T] = [(0, 0)] * (2*T)
    else:
        for t in range(T):
            add([t, T+t, 2*T+t], [1,-1,1], q0[t], "eq")
    # 将终端函数做凸包下包络，线性割线在相邻网格节点间逼近。
    slopes = np.diff(terminal) / np.diff(E)
    for w in range(M):
        off = nbase + w * block
        ib, ic, idis, iu, ie, iz = off, off+T, off+2*T, off+3*T, off+4*T, off+5*T
        obj[ib:ib+T] = cfg.emergency_multiplier * price / M
        obj[iz] = 1 / M
        bounds += [(0, None)] * T + [(0,cfg.step)] * T + [(0,cfg.step)] * T
        bounds += [(0,None)] * T + [(cfg.e_min,cfg.e_max)] * T + [(None,None)]
        for t in range(T):
            # a+b+D-C-U = N
            add([t,ib+t,idis+t,ic+t,iu+t],[1,1,1,-1,-1],net_scen[w,t],"eq")
            ids = [ie+t,ic+t,idis+t]
            cs = [1,-cfg.eta,1/cfg.eta]
            if t:
                ids.append(ie+t-1); cs.append(-1)
                add(ids,cs,0,"eq")
            else:
                add(ids,cs,e0,"eq")
        for j, slope in enumerate(slopes):
            add([ie+T-1,iz],[slope,-1],slope*E[j]-terminal[j],"ub")
    def sparse(kind, nrow):
        ii = [k for (tag,k) in rows if tag == kind]
        jj = [col for (tag,_),col in zip(rows,cols) if tag == kind]
        vv = [v for (tag,_),v in zip(rows,vals) if tag == kind]
        return coo_matrix((vv,(ii,jj)),shape=(nrow,N)).tocsr()
    res = linprog(obj,A_ub=sparse("ub",len(ub)),b_ub=ub,
                  A_eq=sparse("eq",len(eq)),b_eq=eq,bounds=bounds,method="highs",
                  options={"time_limit":cfg.lp_time_limit_s})
    if not res.success:
        raise RuntimeError(f"情景 LP 未求得最优：status={res.status}, {res.message}")
    return np.maximum(res.x[:T],0.0), float(res.fun), float(np.max(np.abs(res.eqlin.residual)))


def _policy_replay(q: np.ndarray, scenarios: np.ndarray, price: np.ndarray,
                   e0: float, terminal: np.ndarray, cfg: Config):
    E, _, _, _ = _transition(cfg)
    M,T = scenarios.shape
    # 每条情景独立逆推后取均值，仅作为在线机会成本函数，不用前视路径打分。
    future = np.mean([grid_dp(scenarios[w]-q,price,terminal,cfg)
                      for w in range(M)],axis=0)
    reserve = np.empty(T)
    for t in range(T):
        z = future[t+1] + cfg.emergency_multiplier*price[t]*cfg.eta*E
        reserve[t] = E[np.flatnonzero(z <= z.min()+cfg.tol)[-1]]
    scores=[]
    for w in range(M):
        sim = simulate(scenarios[w],q,reserve,e0,cfg)
        scores.append(float(np.dot(cfg.emergency_multiplier*price,sim["emerg"])
                            + np.interp(sim["e_end"],E,terminal)))
    return reserve,float(np.mean(scores))


def simulate(net: np.ndarray,q: np.ndarray,reserve: np.ndarray,e0: float,cfg: Config):
    T=len(q); e=float(e0)
    ch=np.zeros(T); dis=np.zeros(T); emerg=np.zeros(T); dump=np.zeros(T); soc=np.zeros(T)
    for t in range(T):
        r=float(net[t]-q[t])
        dis[t]=min(max(r,0),cfg.step,cfg.eta*max(e-reserve[t],0))
        ch[t]=min(max(-r,0),cfg.step,(cfg.e_max-e)/cfg.eta)
        emerg[t]=max(r-dis[t],0)
        dump[t]=max(-r-ch[t],0)
        e+=cfg.eta*ch[t]-dis[t]/cfg.eta
        if not cfg.e_min-cfg.tol <= e <= cfg.e_max+cfg.tol:
            raise AssertionError(f"SOC 越界：{e}")
        soc[t]=e
    return dict(charge=ch,discharge=dis,emerg=emerg,dump=dump,soc=soc,e_end=e)


def score_candidates(candidates: list[np.ndarray],scenarios: np.ndarray,
                     price: np.ndarray,e0: float,terminal: np.ndarray,
                     q0: np.ndarray,cfg: Config,
                     fixed_reserve: np.ndarray | None = None):
    evaluations=[]
    E=np.linspace(cfg.e_min,cfg.e_max,cfg.grid_points)
    for q in candidates:
        if fixed_reserve is None:
            reserve,operating=_policy_replay(q,scenarios,price,e0,terminal,cfg)
        else:
            reserve=fixed_reserve
            replay=[]
            for path in scenarios:
                sim=simulate(path,q,reserve,e0,cfg)
                replay.append(np.dot(cfg.emergency_multiplier*price,sim["emerg"])
                              +np.interp(sim["e_end"],E,terminal))
            operating=float(np.mean(replay))
        contract=float(np.dot(price,q+0.5*np.abs(q-q0)))
        evaluations.append((contract+operating,reserve))
    costs=np.array([v[0] for v in evaluations])
    winner=int(np.flatnonzero(costs <= costs.min()+cfg.tol)[0])
    return winner,costs,evaluations[winner][1]


def run(days: int | None = None, out: Path = OUT, export: bool = True):
    started=time.perf_counter(); cfg=Config()
    dates,load,pv,price,reference,release=load_data(cfg)
    w0=calibrate_weight(load,pv,release)
    end=min(365,days) if days is not None else 365
    if end < 1: raise ValueError("--days 必须为正")
    strategies={name:dict(e=cfg.e_initial,records=[],slots=[])
                for name in ("仅0时预报","仅更新水位","仅调整采购","完整策略")}
    lp_count=0; max_lp_residual=0.0
    for d in range(end):
        terminal=terminal_value(d,load,pv,price,reference,cfg)
        day_w0=w0 if d>=31 else calibrate_weight(load,pv,release,cutoff=d)
        for name,state in strategies.items():
            e=float(state["e"]); q0=None; active=None; frozen_reserve=None
            full={key:np.zeros(144) for key in ("q0","active","charge","discharge","emerg","dump","soc")}
            choices=[]
            for hour,next_hour in ((0,6),(6,12),(12,18),(18,24)):
                s=hour*6; stop=next_hour*6
                source_hour=0 if name=="仅0时预报" else hour
                # 不使用后续批次时，0 时情景须取相应未执行时段的切片。
                _,scen0=make_scenarios(d,source_hour,load,pv,reference,release,day_w0,cfg)
                scen=scen0[:,s:] if source_hour==0 else scen0
                p=price[d,s:]
                if hour==0:
                    q,_,resid=_lp_proposal(scen,p,e,terminal,cfg,None)
                    lp_count+=1; max_lp_residual=max(max_lp_residual,resid)
                    q0=q.copy(); active=q.copy()
                    # 0 时计划同样由因果执行器产生保留水位。
                    reserve,_=_policy_replay(q,scen,p,e,terminal,cfg)
                    frozen_reserve=reserve.copy()
                    full["q0"][:]=q0
                    choice="初始计划"
                elif name in ("完整策略","仅调整采购"):
                    proposal,_,resid=_lp_proposal(scen,p,e,terminal,cfg,q0[s:])
                    lp_count+=1; max_lp_residual=max(max_lp_residual,resid)
                    keep=active[s:].copy()
                    mid=0.5*(keep+proposal)
                    winner,scores,reserve=score_candidates(
                        [keep,proposal,mid],scen,p,e,terminal,q0[s:],cfg,
                        fixed_reserve=frozen_reserve[s:] if name=="仅调整采购" else None)
                    active[s:]=[keep,proposal,mid][winner]
                    choice=("保持","完整修约","部分修约")[winner]
                else:
                    reserve,_=_policy_replay(active[s:],scen,p,e,terminal,cfg)
                    choice="保持"
                sim=simulate(load[d,s:stop]-pv[d,s:stop],active[s:stop],
                             reserve[:stop-s],e,cfg)
                for key in ("charge","discharge","emerg","dump","soc"):
                    full[key][s:stop]=sim[key]
                full["active"][s:stop]=active[s:stop]
                e=sim["e_end"]
                choices.append(choice)
            contract=float(np.dot(price[d],full["active"]+0.5*np.abs(full["active"]-full["q0"])))
            emerg_cost=float(np.dot(cfg.emergency_multiplier*price[d],full["emerg"]))
            initial_cost=float(np.dot(price[d],full["q0"]))
            record=dict(date=str(dates[d].date()),strategy=name,e0=float(state["e"]),
                        e_end=e,initial_kwh=float(full["q0"].sum()),
                        final_kwh=float(full["active"].sum()),charge_kwh=float(full["charge"].sum()),
                        discharge_kwh=float(full["discharge"].sum()),emergency_kwh=float(full["emerg"].sum()),
                        dump_kwh=float(full["dump"].sum()),initial_cost=initial_cost,
                        contract_cost=contract,emergency_cost=emerg_cost,total_cost=contract+emerg_cost,
                        changes=sum(x not in ("保持","初始计划") for x in choices),
                        choice_6=choices[1],choice_12=choices[2],choice_18=choices[3])
            state["records"].append(record)
            state["slots"].append(full)
            state["e"]=e
        if (d+1)%7==0 or d+1==end:
            print(f"完成 {d+1}/{end} 天；完整策略正式期费用 "
                  f"{sum(r['total_cost'] for r in strategies['完整策略']['records'][31:]):,.2f} 元",flush=True)
    out.mkdir(parents=True,exist_ok=True)
    details=pd.concat([pd.DataFrame(v["records"]) for v in strategies.values()],ignore_index=True)
    details.to_csv(out/"逐日结果.csv",index=False,encoding="utf-8-sig")
    official=details[details.date>="2025-02-01"]
    summary=official.groupby("strategy",sort=False).agg(days=("date","count"),
        total_cost=("total_cost","sum"),initial_cost=("initial_cost","sum"),
        contract_cost=("contract_cost","sum"),emergency_cost=("emergency_cost","sum"),
        emergency_kwh=("emergency_kwh","sum"),dump_kwh=("dump_kwh","sum"),
        changes=("changes","sum")).reset_index()
    summary.to_csv(out/"策略汇总.csv",index=False,encoding="utf-8-sig")
    # 完整逐时段证据；不让导出模板的四小时聚合成为唯一记录。
    slotrows=[]
    for name,state in strategies.items():
        for d,day in enumerate(state["slots"]):
            if d<31: continue
            for t in range(144):
                slotrows.append((str(dates[d].date()),name,t,day["q0"][t],day["active"][t],
                     day["charge"][t],day["discharge"][t],day["emerg"][t],day["dump"][t],
                     day["soc"][t],load[d,t]-pv[d,t],price[d,t]))
    cols=["date","strategy","slot","q0_kwh","final_kwh","charge_kwh","discharge_kwh",
          "emergency_kwh","dump_kwh","soc_kwh","net_actual_kwh","price_yuan_kwh"]
    pd.DataFrame(slotrows,columns=cols).to_csv(out/"逐时段结果.csv",index=False,encoding="utf-8-sig")
    diag=validate(strategies,load,pv,price,cfg,end)
    diag.update(w0=w0,lp_count=lp_count,max_lp_eq_residual=max_lp_residual,
                elapsed_s=time.perf_counter()-started,days_run=end,
                config=asdict(cfg),data_main=str(DATA/"model_input_10min.csv"),
                data_forecast=str(DATA/"附件3_预报长表.csv"))
    (out/"验证.json").write_text(json.dumps(diag,ensure_ascii=False,indent=2),encoding="utf-8")
    if export and end==365:
        export_result3(strategies,dates,price,out/"result3.xlsx",cfg)
    print(summary.to_string(index=False)); print("验证:",json.dumps(diag,ensure_ascii=False)[:700])
    return summary,diag


def validate(strategies,load,pv,price,cfg,end):
    worst_balance=0.0; worst_soc=0.0; worst_cash=0.0; violations=0
    for name,state in strategies.items():
        for d,day in enumerate(state["slots"]):
            net=load[d]-pv[d]
            balance=day["active"]+day["emerg"]+day["discharge"]-net-day["charge"]-day["dump"]
            worst_balance=max(worst_balance,float(np.max(np.abs(balance))))
            soc=np.r_[state["records"][d]["e0"],day["soc"]]
            transition=np.diff(soc)-cfg.eta*day["charge"]+day["discharge"]/cfg.eta
            worst_soc=max(worst_soc,float(np.max(np.abs(transition))))
            violations+=int(np.count_nonzero((soc<cfg.e_min-cfg.tol)|(soc>cfg.e_max+cfg.tol)))
            violations+=int(np.count_nonzero((day["charge"]>cfg.step+cfg.tol)|
                        (day["discharge"]>cfg.step+cfg.tol)|(day["active"]< -cfg.tol)))
            cash=np.dot(price[d],day["active"]+0.5*np.abs(day["active"]-day["q0"])
                    +cfg.emergency_multiplier*day["emerg"])
            worst_cash=max(worst_cash,abs(cash-state["records"][d]["total_cost"]))
    return dict(max_balance_residual_kwh=worst_balance,max_soc_transition_residual_kwh=worst_soc,
                max_cash_residual_yuan=worst_cash,hard_constraint_violations=violations)


def export_result3(strategies,dates,price,out,cfg):
    from openpyxl import load_workbook
    from copy import copy
    wb=load_workbook(TEMPLATE)
    state=strategies["完整策略"]
    for d in range(31,365):
        row=d-29; day=state["slots"][d]
        for sheet,key in (("计划购电量","q0"),("调整购电量","active")):
            ws=wb[sheet]
            for t,value in enumerate(day[key]): ws.cell(row,2+t,round(float(value),6))
            ws.cell(row,146,round(float(day[key].sum()),6))
            if key=="q0": cost=float(np.dot(price[d],day[key]))
            else: cost=float(np.dot(price[d],day[key]+0.5*np.abs(day[key]-day["q0"])))
            ws.cell(row,147,round(cost,6))
    ws=wb["充放电量"]
    charge_styles=[[copy(ws.cell(sample,c)._style) for c in range(1,7)]
                   for sample in (2,3)]
    for r in range(ws.max_row,1,-1): ws.delete_rows(r)
    for d in range(31,365):
        day=state["slots"][d]; rec=state["records"][d]
        for j in range(6):
            row=2+6*(d-31)+j
            for c in range(1,7):
                ws.cell(row,c)._style=copy(charge_styles[0 if j==0 else 1][c-1])
            if j==0:
                ws.cell(row,1,dates[d].to_pydatetime()); ws.cell(row,1).number_format="yyyy-mm-dd"
                ws.cell(row,5,"0:00"); ws.cell(row,6,round(rec["e0"],6))
            if j==1:
                ws.cell(row,5,"24:00"); ws.cell(row,6,round(rec["e_end"],6))
            ws.cell(row,2,f"{4*j}:00-{4*j+4}:00")
            ws.cell(row,3,round(float(day["charge"][24*j:24*(j+1)].sum()),6))
            ws.cell(row,4,round(float(day["discharge"][24*j:24*(j+1)].sum()),6))
    ws=wb["紧急购电量"]
    for r in range(ws.max_row,1,-1): ws.delete_rows(r)
    row=2
    for d in range(31,365):
        values=state["slots"][d]["emerg"]
        events=[]; t=0
        while t<144:
            if values[t]<=cfg.tol: t+=1; continue
            start=t; amount=0.0
            while t<144 and values[t]>cfg.tol:
                amount+=values[t]; t+=1
            def label(k): return f"{k//6}:{(k%6)*10:02d}" if k<144 else "24:00"
            events.append((f"{label(start)}-{label(t)}",amount))
        for j,(interval,amount) in enumerate(events or [(None,0.0)]):
            if j==0:
                ws.cell(row,1,dates[d].to_pydatetime()); ws.cell(row,1).number_format="yyyy-mm-dd"
            ws.cell(row,2,interval); ws.cell(row,3,round(float(amount),6)); row+=1
    wb.save(out)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--days",type=int,default=None,help="从 1 月 1 日起跑的自然日数；全年默认 365")
    ap.add_argument("--out",type=Path,default=OUT)
    ap.add_argument("--no-export",action="store_true")
    args=ap.parse_args()
    run(args.days,args.out,not args.no_export)


if __name__=="__main__": main()
