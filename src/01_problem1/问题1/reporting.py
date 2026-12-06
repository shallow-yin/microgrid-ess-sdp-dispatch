from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
import pandas as pd

from config import ModelConfig
from optimizer import Solution, baseline

PALETTE = ["#170489", "#4B03A1", "#7907A8", "#A31F97", "#C5437A", "#DD6462", "#F08946", "#FCB433"]
SONGTI = FontProperties(fname=r"C:\Windows\Fonts\simsun.ttc")


def summary(solution: Solution, data: pd.DataFrame, config: ModelConfig, base_cost: float) -> dict:
    t = solution.table
    pv = t["光伏(kW)"].sum() * config.dt_h
    curtailed = t["弃光(kW)"].sum() * config.dt_h
    charged = t["充电(kW)"].sum() * config.dt_h
    discharged = t["放电(kW)"].sum() * config.dt_h
    return {"模型": solution.kind, "状态": solution.status, "购电费用(元)": solution.objective,
            "总购电量(kWh)": t["购电(kW)"].sum() * config.dt_h,
            "总充电量(kWh)": charged, "总放电量(kWh)": discharged,
            "光伏发电量(kWh)": pv, "弃光量(kWh)": curtailed,
            "光伏消纳率": (pv - curtailed) / pv if pv else 1.0,
            "储能节省费用(元)": base_cost - solution.objective,
            "储能节省比例": (base_cost - solution.objective) / base_cost if base_cost else 0.0,
            "最大约束残差": solution.max_residual, "同时充放电时段数": len(solution.simultaneous_periods)}


def write_outputs(out_dir: Path, data: pd.DataFrame, milp: Solution, lp: Solution, config: ModelConfig):
    out_dir.mkdir(parents=True, exist_ok=True)
    b = baseline(data, config)
    base_cost = float((b["购电(kW)"] * b["电价(元/kWh)"]).sum() * config.dt_h)
    summaries = pd.DataFrame([summary(milp, data, config, base_cost), summary(lp, data, config, base_cost),
                              {"模型": "无储能基准", "状态": "Computed", "购电费用(元)": base_cost,
                               "总购电量(kWh)": b["购电(kW)"].sum() * config.dt_h,
                               "总充电量(kWh)": 0.0, "总放电量(kWh)": 0.0,
                               "光伏发电量(kWh)": b["光伏(kW)"].sum() * config.dt_h,
                               "弃光量(kWh)": b["弃光(kW)"].sum() * config.dt_h,
                               "光伏消纳率": 1 - b["弃光(kW)"].sum() / b["光伏(kW)"].sum() if b["光伏(kW)"].sum() else 1.0,
                               "储能节省费用(元)": 0.0, "储能节省比例": 0.0, "最大约束残差": 0.0,
                               "同时充放电时段数": 0}])
    comparison = summaries[["模型", "购电费用(元)", "总购电量(kWh)", "总充电量(kWh)", "总放电量(kWh)", "弃光量(kWh)", "光伏消纳率"]].copy()
    checks = pd.DataFrame([_checks(milp, config, require_no_simultaneous=True),
                           _checks(lp, config, require_no_simultaneous=False)])
    with pd.ExcelWriter(out_dir / "问题一调度结果.xlsx", engine="openpyxl") as writer:
        milp.table.to_excel(writer, sheet_name="MILP时段明细", index=False)
        lp.table.to_excel(writer, sheet_name="LP时段明细", index=False)
        summaries.to_excel(writer, sheet_name="结果汇总", index=False)
        comparison.to_excel(writer, sheet_name="模型对比", index=False)
        checks.to_excel(writer, sheet_name="约束校验", index=False)
    milp.table.to_csv(out_dir / "问题一调度结果.csv", index=False, encoding="utf-8-sig")
    _plots(out_dir, milp, lp, config)
    return summaries, checks


def _checks(solution: Solution, config: ModelConfig, require_no_simultaneous: bool) -> dict:
    table = solution.table
    curtail = table["弃光(kW)"] > config.tolerance
    invalid_curtail = curtail & ((table["购电(kW)"] > config.tolerance) | (table["放电(kW)"] > config.tolerance))
    soc_in_bounds = table["SOC(kWh)"].between(config.e_min_kwh - config.tolerance, config.e_max_kwh + config.tolerance).all()
    ok = solution.max_residual <= config.tolerance and soc_in_bounds and not invalid_curtail.any()
    if require_no_simultaneous:
        ok = ok and not solution.simultaneous_periods
    return {"模型": solution.kind, "状态": solution.status, "最大约束残差": solution.max_residual,
            "SOC边界通过": soc_in_bounds, "弃光来源通过": not invalid_curtail.any(),
            "异常弃光时段": ",".join(str(i + 1) for i in invalid_curtail[invalid_curtail].index) or "无",
            "同时充放电时段": ",".join(map(str, solution.simultaneous_periods)) or "无",
            "约束校验通过": ok}


def _style_axis(ax):
    ax.grid(False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#B8B8B8")
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(axis="both", colors="#555555", width=0.7, length=3)


def _set_time_axis(ax):
    ax.set_xlim(0, 144)
    ax.set_xticks(list(range(0, 145, 24)))
    ax.set_xticklabels([f"{h:02d}:00" for h in range(0, 25, 4)], fontsize=10)
    ax.set_xlabel("时间", fontproperties=SONGTI, fontsize=12, labelpad=8)


def _plots(out_dir: Path, milp: Solution, lp: Solution, config: ModelConfig):
    plt.rcParams.update({"font.family": "Times New Roman", "axes.unicode_minus": False,
                         "figure.dpi": 150, "savefig.dpi": 300})
    t = milp.table
    assert len(t) == 144
    soc = [float(t.iloc[0]['SOC起始(kWh)'])] + t['SOC(kWh)'].tolist()
    # 绘图副本增加终止边界；不改变原始调度结果。
    from types import SimpleNamespace
    milp = SimpleNamespace(table=pd.concat([t, t.iloc[[-1]]], ignore_index=True), objective=milp.objective)
    lp = SimpleNamespace(table=pd.concat([lp.table, lp.table.iloc[[-1]]], ignore_index=True), objective=lp.objective)
    t = milp.table
    x = range(145)

    # 图1：调度功率
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    ax.plot(x, t["负荷(kW)"], color=PALETTE[0], lw=2.0, label="负荷")
    ax.plot(x, t["光伏(kW)"], color=PALETTE[6], lw=2.0, label="光伏")
    ax.plot(x, t["购电(kW)"], color=PALETTE[3], lw=1.8, label="购电")
    ax.plot(x, t["充电(kW)"], color=PALETTE[7], lw=1.8, label="充电")
    ax.plot(x, t["放电(kW)"], color=PALETTE[4], lw=1.8, label="放电")
    _set_time_axis(ax)
    ax.set_ylabel("功率（kW）", fontproperties=SONGTI, fontsize=12, labelpad=8)
    _style_axis(ax)
    ax.legend(prop=SONGTI, frameon=False, loc="upper left", fontsize=10, handlelength=2.2, ncol=5)
    fig.tight_layout()
    for line in ax.lines:
        line.set_drawstyle('steps-post')
    fig.savefig(out_dir / "问题一调度图.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # 图2：电价与SOC
    fig, ax1 = plt.subplots(figsize=(10.5, 4.8))
    ax1.plot(x, t["电价(元/kWh)"], color=PALETTE[3], lw=1.8, label="电价")
    ax1.set_ylabel("电价（元/kWh）", fontproperties=SONGTI, fontsize=12, labelpad=8)
    _set_time_axis(ax1)
    _style_axis(ax1)
    ax2 = ax1.twinx()
    ax2.plot(x, soc, drawstyle='default', color=PALETTE[0], lw=2.0, label="SOC")
    ax2.set_ylabel("SOC（kWh）", fontproperties=SONGTI, fontsize=12, labelpad=8)
    ax2.spines["top"].set_visible(False)
    ax2.spines["left"].set_visible(False)
    ax2.spines["bottom"].set_visible(False)
    ax2.spines["right"].set_color("#B8B8B8")
    ax2.spines["right"].set_linewidth(0.8)
    ax2.tick_params(axis="y", colors="#555555", width=0.7, length=3)
    ax1.legend(ax1.get_lines() + ax2.get_lines(), ["电价", "SOC"], prop=SONGTI, frameon=False,
               loc="upper left", fontsize=10.5, handlelength=2.2)
    fig.tight_layout()
    for line in ax1.lines:
        line.set_drawstyle('steps-post')
    fig.savefig(out_dir / "问题一电价与SOC图.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # 图3：LP/MILP 对比
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    axes[0].bar([0, 1], [milp.objective, lp.objective], color=[PALETTE[0], PALETTE[6]], width=0.5)
    axes[0].set_xticks([0, 1])
    axes[0].set_xticklabels(["MILP", "LP"], fontsize=11)
    axes[0].set_ylabel("购电费用（元）", fontproperties=SONGTI, fontsize=11, labelpad=8)
    _style_axis(axes[0])
    axes[1].plot(x, milp.table["充电(kW)"], color=PALETTE[7], lw=1.6, label="MILP充电")
    axes[1].plot(x, lp.table["充电(kW)"], color=PALETTE[7], lw=1.6, ls="--", label="LP充电")
    axes[1].plot(x, milp.table["放电(kW)"], color=PALETTE[4], lw=1.6, label="MILP放电")
    axes[1].plot(x, lp.table["放电(kW)"], color=PALETTE[4], lw=1.6, ls="--", label="LP放电")
    _set_time_axis(axes[1])
    axes[1].set_ylabel("功率（kW）", fontproperties=SONGTI, fontsize=11, labelpad=8)
    _style_axis(axes[1])
    axes[1].legend(prop=SONGTI, frameon=False, loc="upper left", fontsize=9, handlelength=2.0)
    fig.tight_layout()
    for line in axes[1].lines:
        line.set_drawstyle('steps-post')
    fig.savefig(out_dir / "问题一LP_MILP对比图.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
