from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "问题1"))
from config import ModelConfig
from data_io import load_input
from optimizer import solve_dispatch


@dataclass
class ConvexPL:
    left: float
    value: float
    segments: list[tuple[float, float]]  # (length, slope), increasing slopes

    @property
    def right(self):
        return self.left + sum(max(0.0, l) for l, _ in self.segments)

    def knots(self):
        out = [self.left]; x = self.left
        for length, _ in self.segments[:-1]:
            x += length; out.append(x)
        return out

    def eval(self, x: float) -> float:
        if x < self.left - 1e-8 or x > self.right + 1e-8:
            return float("inf")
        x = min(max(x, self.left), self.right); ans = self.value; pos = self.left
        for length, slope in self.segments:
            take = min(max(x - pos, 0.0), length); ans += take * slope; pos += length
            if pos >= x - 1e-10: break
        return ans

    def clip(self, left: float, right: float) -> "ConvexPL":
        left, right = max(left, self.left), min(right, self.right)
        if right < left - 1e-8: return ConvexPL(left, float("inf"), [])
        val = self.eval(left); cuts = [left] + [k for k in self.knots()[1:] if left < k < right] + [right]
        seg = []
        for a, b in zip(cuts[:-1], cuts[1:]):
            mid = (a + b) / 2; slope = self.slope(mid); seg.append((b - a, slope))
        return ConvexPL(left, val, _merge(seg))

    def slope(self, x: float) -> float:
        pos = self.left
        for length, slope in self.segments:
            if x <= pos + length + 1e-9: return slope
            pos += length
        return self.segments[-1][1] if self.segments else 0.0


def _merge(segments):
    # 必须按“斜率”升序：ConvexPL 的凸性由段的斜率单调递增表达，按段长排序会打乱
    # 段长与斜率的对应关系，eval/slope 全部失效。
    out = []
    for length, slope in sorted(((l, s) for l, s in segments if l > 1e-9), key=lambda p: p[1]):
        if out and abs(out[-1][1] - slope) < 1e-9: out[-1] = (out[-1][0] + length, slope)
        else: out.append((length, slope))
    return out


def stage_kernel(N, c, cfg: ModelConfig) -> ConvexPL:
    """单时段成本 phi(x) = c * max(N + psi(x), 0)，自变量为 SOC 增量 x。

    psi(x) 为从电网多取的交流电量：充电支路 x/eta_ch，放电支路 eta_dis*x。
    零点在 x = -N/eta_dis（N>0 时放电到不购电）与 x = -N*eta_ch（N<0 即光伏
    盈余时充电到不购电），两者都必须作为折点，否则盈余时段的核函数是错的。
    """
    lo, hi = -cfg.p_max_kw * cfg.dt_h / cfg.eta_dis, cfg.p_max_kw * cfg.dt_h * cfg.eta_ch
    z_dis, z_ch = -N / cfg.eta_dis, -N * cfg.eta_ch
    cuts = sorted(set([lo, hi, 0.0] + [z for z in (z_dis, z_ch) if lo < z < hi]))
    def phi(x):
        psi = x / cfg.eta_ch if x >= 0 else cfg.eta_dis * x
        return c * max(N + psi, 0.0)
    seg = [(b - a, (phi(b) - phi(a)) / (b - a)) for a, b in zip(cuts[:-1], cuts[1:])]
    return ConvexPL(lo, phi(lo), _merge(seg))


def inf_convolution(f: ConvexPL, h: ConvexPL) -> ConvexPL:
    # Slopes of a one-dimensional convex infimal convolution are the ordered
    # merge of the two slope measures; domains and left values add.
    # 前提：f 与 h 均为凸函数——因此值函数必须在 y = -E 上取反射后再卷积。
    return ConvexPL(f.left + h.left, f.value + h.value, _merge(f.segments + h.segments))


def solve_dp(frame: pd.DataFrame, cfg=ModelConfig()):
    """在反射变量 y = -E 上做无网格连续状态 DP。

    R_t(y) = min_x [ phi_t(x) + R_{t+1}(y - x) ]，即单时段成本核与后继值函数的
    下确界卷积；phi_t 与 R_{t+1} 均为凸函数，因此可直接做斜率归并。若沿用未经
    反射的 F_t(E) = min_x [ phi_t(x) + F_{t+1}(E + x) ]，核函数 phi_t(-v) 是凹的，
    斜率归并不成立。
    """
    n = len(frame); S = cfg.p_max_kw * cfg.dt_h
    functions = [None] * (n + 2)
    functions[n + 1] = ConvexPL(-cfg.e_final_kwh, 0.0, [])
    for t in range(n, 0, -1):
        row = frame.iloc[t - 1]; N = (row["负荷(kW)"] - row["光伏(kW)"]) * cfg.dt_h
        raw = inf_convolution(functions[t + 1], stage_kernel(N, row["电价(元/kWh)"], cfg))
        rem = n - t + 1
        # 反向可达漏斗：还需 rem 个时段回到 e_final，故当前库存 E 必须满足
        #   E + rem*eta_ch*S >= e_final  （充电能力上限，决定下界）
        #   E - rem*S/eta_dis <= e_final （放电能力上限，决定上界）
        # 即 I_t = [e_final - rem*eta_ch*S, e_final + rem*S/eta_dis]。
        # 注意别写反：下界用的是“最大充电涨量”eta_ch*S，不是放电跌量 S/eta_dis。
        Elo = max(cfg.e_min_kwh, cfg.e_final_kwh - rem * cfg.eta_ch * S)
        Ehi = min(cfg.e_max_kwh, cfg.e_final_kwh + rem * S / cfg.eta_dis)
        functions[t] = raw.clip(-Ehi, -Elo)
    y = -cfg.e_initial_kwh; rows = []
    for t in range(1, n + 1):
        row = frame.iloc[t - 1]; N = (row["负荷(kW)"] - row["光伏(kW)"]) * cfg.dt_h; c = row["电价(元/kWh)"]
        fn = functions[t + 1]; Slo, Shi = -S / cfg.eta_dis, cfg.eta_ch * S
        candidates = [Slo, Shi, 0.0, -N / cfg.eta_dis, -N * cfg.eta_ch]
        candidates += [y - k for k in fn.knots() + [fn.left, fn.right]]
        candidates = [x for x in candidates if Slo - 1e-8 <= x <= Shi + 1e-8 and fn.left - 1e-8 <= y - x <= fn.right + 1e-8]
        if not candidates: raise RuntimeError(f"DP forward recovery has no feasible action at t={t}")
        def cost(x):
            psi = x / cfg.eta_ch if x >= 0 else cfg.eta_dis * x
            return c * max(N + psi, 0.0) + fn.eval(y - x)
        x = min(candidates, key=lambda q: (cost(q), abs(q)))
        psi = x / cfg.eta_ch if x >= 0 else cfg.eta_dis * x
        g = max(N + psi, 0.0); E = -y + x
        rows.append({"时间": row["时间"], "电价(元/kWh)": c, "负荷(kW)": row["负荷(kW)"], "光伏(kW)": row["光伏(kW)"], "内部增量(kWh)": x, "购电量(kWh)": g, "充电量(kWh)": x / cfg.eta_ch if x >= 0 else 0.0, "放电量(kWh)": -cfg.eta_dis * x if x < 0 else 0.0, "SOC(kWh)": E, "费用(元)": c * g})
        y -= x
    return functions, pd.DataFrame(rows)

