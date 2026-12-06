"""连续状态条件期望 DP（Slope Trick）+ 采购候选与动态保留水位。

合并了原来的 plfast.py（凸分段线性代数）与 dp2.py（反射变量递推）——二者是同一件事的
两半：价值函数由"斜率测度"表示，条件期望是一次斜率测度的有序归并，折点剪枝按弦偏差做。
两个约定必须记牢（详见下面各段原文）：

    · 状态用**反射变量** y = −E。直接对 E 递推会失败，反射之后下确界卷积才等于斜率测度
      的升序归并；
    · 段表必须按**斜率升序**存放，同斜率合并。顺序错了仍是合法折线，但不再是最优值函数。

合并时把原 dp2.py 的模块级容差 EPS 改名为 **EPS_DP**：两个源文件都定义了 `EPS` 但取值
不同（1e-9 与 1e-12），拼进同一个模块会静默互相覆盖，段表运算的零宽判据会被放大千倍。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from config import Model2Config


# ══════════════════════════════════════════════════════════════════════════════
# 1、凸分段线性引擎（原 plfast.py）
# ══════════════════════════════════════════════════════════════════════════════
# 数组化凸分段线性函数：斜率归并 + 折点剪枝。
#
# 与 问题1dp/dp_model.py 的 ConvexPL 是同一套代数（斜率升序的“段长–斜率”表示、
# 下确界卷积 = 斜率测度归并），区别只有两点：
#   1. 折点与函数值存成 numpy 数组，eval/slope 用 searchsorted 与 np.interp，
#      不再逐段线性扫描；
#   2. 三状态条件期望 W = Σ_k P_k·R(·,k) 需要把三条折线的折点取并集，折点数每步
#      乘 3，必须剪枝，否则 144 步后组合爆炸。
#
# 剪枝的合法性：下确界卷积在 sup 范数下是 1-Lipschitz 的，
#     |min_x(h+f) − min_x(h+g)| ≤ max|f − g|,
# 误差只会逐层累加而不会放大；把相邻两段 (L1,s1)、(L2,s2) 用弦（加权平均斜率）
# 合并，函数在合并区间的偏差不超过
#     δ = L1·L2/(L1+L2)·|s2−s1|,
# 且合并后仍凸（弦在折线上方）。因此按 δ 从小到大成批合并，总误差有界可报。



EPS = 1e-12


class PL:
    """折点 xs（升序）与折点值 ys 表示的凸分段线性函数。"""

    __slots__ = ("xs", "ys", "slopes")

    def __init__(self, xs, ys):
        xs = np.asarray(xs, dtype=float)
        ys = np.asarray(ys, dtype=float)
        if xs.ndim != 1 or xs.size < 2:
            raise ValueError("PL 至少需要两个折点。")
        if np.any(np.diff(xs) <= 0):
            raise ValueError("PL 折点必须严格递增。")
        self.xs, self.ys = xs, ys
        self.slopes = np.diff(ys) / np.diff(xs)

    # —— 基本属性
    @property
    def left(self) -> float:
        return float(self.xs[0])

    @property
    def right(self) -> float:
        return float(self.xs[-1])

    @property
    def value(self) -> float:
        return float(self.ys[0])

    @property
    def n_segments(self) -> int:
        return self.xs.size - 1

    def knots(self) -> list[float]:
        return self.xs.tolist()

    def segments(self) -> list[tuple[float, float]]:
        return list(zip(np.diff(self.xs).tolist(), self.slopes.tolist()))

    # —— 求值
    def eval(self, x: float) -> float:
        if x < self.left - 1e-9 or x > self.right + 1e-9:
            return float("inf")
        x = min(max(float(x), self.left), self.right)
        i = int(np.searchsorted(self.xs, x, side="right")) - 1
        i = min(max(i, 0), self.n_segments - 1)
        return float(self.ys[i] + self.slopes[i] * (x - self.xs[i]))

    def eval_many(self, x) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        return np.interp(x, self.xs, self.ys)

    def slope_at(self, x: float) -> float:
        i = int(np.searchsorted(self.xs, float(x), side="right")) - 1
        return float(self.slopes[min(max(i, 0), self.n_segments - 1)])

    # —— 变换
    def clip(self, lo: float, hi: float) -> "PL":
        lo, hi = max(lo, self.left), min(hi, self.right)
        if hi <= lo:
            return PL([lo - EPS, hi + EPS], [self.eval(lo)] * 2)
        inner = self.xs[(self.xs > lo + EPS) & (self.xs < hi - EPS)]
        cuts = np.concatenate(([lo], inner, [hi]))
        return PL(cuts, self.eval_many(cuts))

    def reflect(self) -> "PL":
        """按 z ↦ −z 反射：凸折线反射后仍凸，即 E 空间与 y 空间互换。"""
        return PL(-self.xs[::-1], self.ys[::-1])

    def argmin_interval(self) -> tuple[float, float]:
        """argmin 区间 [左端, 右端]：斜率跨零处。"""
        up = np.nonzero(self.slopes >= -1e-9)[0]
        down = np.nonzero(self.slopes <= 1e-9)[0]
        if up.size == 0:
            return self.right, self.right
        if down.size == 0:
            return self.left, self.left
        return float(self.xs[up[0]]), float(self.xs[down[-1] + 1])

    def __repr__(self) -> str:
        return (f"PL([{self.left:.1f},{self.right:.1f}], 折点 {self.xs.size}, "
                f"斜率 {self.slopes[0]:.4f}→{self.slopes[-1]:.4f})")


# —— 构造 ---------------------------------------------------------------------

def _compact(xs: np.ndarray, ys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """去掉斜率不变的多余折点，保持表示最简。"""
    if xs.size <= 2:
        return xs, ys
    slopes = np.diff(ys) / np.diff(xs)
    keep = np.concatenate(([True], np.abs(np.diff(slopes)) > 1e-12, [True]))
    return xs[keep], ys[keep]


def from_cuts(cuts, values) -> PL:
    cuts = np.asarray(cuts, dtype=float)
    values = np.asarray(values, dtype=float)
    order = np.argsort(cuts, kind="stable")
    cuts, values = cuts[order], values[order]
    keep = np.concatenate(([True], np.diff(cuts) > EPS))
    cuts, values = cuts[keep], values[keep]
    xs, ys = _compact(cuts, values)
    return PL(xs, ys)


def from_segments(left: float, value: float, segments) -> PL:
    """按 (段长, 斜率) 列表构造；斜率按升序合并，等斜率段相加。"""
    segs = sorted(((float(l), float(s)) for l, s in segments if l > EPS), key=lambda p: p[1])
    merged: list[tuple[float, float]] = []
    for length, slope in segs:
        if merged and abs(merged[-1][1] - slope) < 1e-12:
            merged[-1] = (merged[-1][0] + length, slope)
        else:
            merged.append((length, slope))
    xs = [float(left)]
    ys = [float(value)]
    for length, slope in merged:
        xs.append(xs[-1] + length)
        ys.append(ys[-1] + slope * length)
    return PL(xs, ys)


def constant(lo: float, hi: float, value: float = 0.0) -> PL:
    return PL([lo, hi], [value, value])


# —— 核心运算 -----------------------------------------------------------------

def convolve(f: PL, g: PL) -> PL:
    """下确界卷积 (f □ g)(y) = min_x [f(x) + g(y−x)]：斜率测度归并，精确。"""
    segs = f.segments() + g.segments()
    return from_segments(f.left + g.left, f.value + g.value, segs)


def weighted_sum(funcs: list[PL], weights, lo: float, hi: float,
                 n_max: int = 0, eps: float = 1e-2) -> tuple[PL, float]:
    """条件期望 Σ w_k·f_k：折点取并集后线性插值，再按弦偏差 eps 剪枝。

    返回 (折线, 剪枝引入的 sup 范数误差)。折点不并集会错位——各条折线的折点位置
    不同，直接拼接斜率序列相当于给不同的库存点配了错误的斜率。
    """
    cuts = np.unique(np.concatenate([f.xs for f in funcs] + [np.array([lo, hi])]))
    cuts = cuts[(cuts >= lo - EPS) & (cuts <= hi + EPS)]
    if cuts.size < 2 or cuts[0] > lo + EPS or cuts[-1] < hi - EPS:
        raise ValueError("条件期望要求所有价值函数覆盖同一库存区间。")
    acc = np.zeros_like(cuts)
    for f, w in zip(funcs, weights):
        acc += float(w) * f.eval_many(cuts)
    pl = from_cuts(cuts, acc)
    if n_max and pl.n_segments > n_max:
        return prune(pl, n_max, eps)
    return pl, 0.0


def max_deviation(f: PL, g: PL) -> float:
    """两条折线的 sup 范数偏差：折点并集上两端取值的最大差（分段线性，精确）。"""
    cuts = np.unique(np.concatenate([f.xs[(f.xs >= g.left) & (f.xs <= g.right)], g.xs]))
    return float(np.max(np.abs(f.eval_many(cuts) - g.eval_many(cuts))))


def _chord_dev(xs: list, ys: list, i: int, j: int) -> float:
    """弦 (x_i,y_i)—(x_j,y_j) 与折线在中间折点上的最大垂直偏差（凸函数下非负）。

    纯 Python 实现：剪枝趟里每个簇只有个位数折点，numpy 的调用开销远大于算术本身。
    """
    if j - i < 2:
        return 0.0
    xi, yi = xs[i], ys[i]
    slope = (ys[j] - yi) / (xs[j] - xi)
    worst = 0.0
    for m in range(i + 1, j):
        dev = yi + slope * (xs[m] - xi) - ys[m]
        if dev > worst:
            worst = dev
    return worst


def prune(pl: PL, n_max: int, eps: float = 1e-2) -> tuple[PL, float]:
    """顺序剪枝：用弦替代一段折线，只要该弦与折线的最大偏差不超过 eps。

    注意不能用"相邻两段合并代价"这类局部判据：折点并集会产生大量近乎零长度的段，
    长度为零的段其局部代价恒为 0，却可能携带真实的斜率跳变，逐个合并的代价之
    和与真实偏差可以相差三个量级（实测 0.6 元 vs 769 元）。改用弦偏差判据后，
    每个簇的偏差都被 eps 直接控制，整个函数的 sup 偏差 ≤ eps 是**可证的**。

    凸函数下弦偏差对右端点单调不减（凸函数的弦斜率随右端右移单调增），故用倍增
    试探 + 二分定位每个簇的右端。段数若仍超过 n_max，则放大 eps 重试，返回实际
    达到的偏差 eps*，误差上界照样可报。
    """
    n = pl.xs.size
    if n - 1 <= n_max:
        return pl, 0.0
    xs, ys = pl.xs.tolist(), pl.ys.tolist()
    for _ in range(24):
        keep = [0]
        i, guess = 0, 4                             # 用上个簇的规模预测下一个簇
        while i < n - 1:
            j, step = i + 1, max(1, guess)          # j=i+1 恒可行（簇内无折点）
            while j + step <= n - 1 and _chord_dev(xs, ys, i, j + step) <= eps:
                j += step
                step *= 2
            lo, hi = j, min(j + step, n - 1)
            while lo + 1 < hi:
                mid = (lo + hi) // 2
                if _chord_dev(xs, ys, i, mid) <= eps:
                    lo = mid
                else:
                    hi = mid
            if hi > lo and _chord_dev(xs, ys, i, hi) <= eps:
                lo = hi
            keep.append(lo)
            guess = lo - i
            i = lo
        out = from_cuts(pl.xs[keep], pl.ys[keep])
        if out.n_segments <= n_max:
            return out, eps
        eps *= 2.0
    return out, eps


# ══════════════════════════════════════════════════════════════════════════════
# 2、反射变量条件期望 DP（原 dp2.py）
# ══════════════════════════════════════════════════════════════════════════════
# 问题二的连续状态 DP：状态反射 + 单段线性核的下确界卷积。
#
# 算符与 问题1dp 完全一致（凸分段线性 + 斜率测度归并），只是折点用数组存、并把
# 三状态条件期望的折点并集剪枝，否则 144 步后组合爆炸（见 dp_model 文档）。
#
# 值函数在**反射变量 y = −E** 上递推（E 上凸 ⇒ y 上凸）：
#
#     R_t(y, k) = min_x [ h_{t,k}(x) + W_{t+1,k}(y − x) ],   W = Σ_{k'} P(k'|k)·R_{t+1}(·, k')
#
# 严格单向动作集使单步核退化为**单段直线**，卷积只需把一条斜率插进已排序的斜率序列：
#   · 缺电 r > 0：只允许放电，h(x) = 5c(r + ηx)，x ∈ [−min(S,r)/η, 0]，斜率 5cη；
#   · 富余 r ≤ 0：只允许充电，h(x) = 0，x ∈ [0, η·min(S,−r)]，斜率 0。
#
# 终端条件为跨日残值 H_d(e) = F̂_{d+1}(e) − F̂_{d+1}(6000)：用同一套引擎对次日全景曲线
# （自由终端、覆盖全物理区间）反向递推得到。
#
# 保留水位 R_t(k) = max argmin_{e∈[E_min,E_max]} {5c_t·η·e + W_{t+1,k}(e)} 与情景无关，
# 因此每天每个时间槽只需算一次，逐情景仿真时是 O(1) 查表。



EPS_DP = 1e-9
EPS_W = 1e-6        # 退化动作集（r = 0）时核的占位宽度，宽度内的取值误差 < 1e-6·斜率


@dataclass
class Value:
    """一次后向递推的产物：各时段价值函数、条件期望、折点剪枝误差累计。"""
    funcs: list[list[PL]]
    Ws: list[list[PL]]
    error: float = 0.0
    T: int = 0
    K: int = 1

    def __getitem__(self, t: int) -> list[PL]:
        return self.funcs[t]


# —— 基础工具 -----------------------------------------------------------------

def box_y(cfg: Model2Config) -> tuple[float, float]:
    """E ∈ [E_min, E_max] 在反射变量 y = −E 下的区间。"""
    return -cfg.e_max_kwh, -cfg.e_min_kwh


def psi(x: float, cfg: Model2Config) -> float:
    """动作折算：储能从电网多取的交流电量。"""
    return x / cfg.eta_ch if x >= 0 else cfg.eta_dis * x


# —— 单步核 -------------------------------------------------------------------

def kernel_deficit(r: float, c: float, cfg: Model2Config) -> PL:
    """缺电 r > 0：只允许放电、不允许反向卖电，核为一段斜率 5cη 的直线。"""
    span = min(cfg.step_kwh, r) / cfg.eta_dis
    if span <= EPS_DP:                                     # r → 0：动作集退化为 {0}
        return constant(-EPS_W, 0.0, c * cfg.penalty * r)
    return PL([-span, 0.0],
              [c * cfg.penalty * max(r - cfg.step_kwh, 0.0), c * cfg.penalty * r])


def kernel_surplus(r: float, c: float, cfg: Model2Config) -> PL:
    """富余 r ≤ 0：只允许充电，当期紧急购电费用恒为 0，核为一段水平线。"""
    width = cfg.eta_ch * min(cfg.step_kwh, max(-r, 0.0))
    if width <= EPS_DP:                                    # r = 0：动作集退化为 {0}
        return constant(0.0, EPS_W, 0.0)
    return PL([0.0, width], [0.0, 0.0])


def kernel_of(r: float, c: float, cfg: Model2Config) -> PL:
    return kernel_surplus(r, c, cfg) if r <= 0 else kernel_deficit(r, c, cfg)


def stage_kernel(net_kwh: float, c: float, cfg: Model2Config) -> PL:
    """确定性基准的单时段核 phi(x) = c·[n + ψ(x)]^+，与 问题1dp.stage_kernel 同构。

    零点 x = −n/η_dis（放电到不购电）与 x = −n·η_ch（充电到不购电）都必须作为折点，
    否则盈余时段的核函数是错的。
    """
    lo, hi = -cfg.step_kwh / cfg.eta_dis, cfg.step_kwh * cfg.eta_ch
    cuts = sorted({lo, hi, 0.0} | {z for z in (-net_kwh / cfg.eta_dis, -net_kwh * cfg.eta_ch)
                                  if lo < z < hi})
    vals = [c * max(net_kwh + psi(x, cfg), 0.0) for x in cuts]
    return from_cuts(cuts, vals)# —— 反向递推 -----------------------------------------------------------------

def backward(kernels, P: np.ndarray, terminal_y: PL, cfg: Model2Config) -> Value:
    """kernels[t-1][k] 为第 t 时段状态 k 的单步核；P[t-1][k] 为条件转移概率行。"""
    T = len(kernels)
    K = int(P.shape[1])
    lo, hi = box_y(cfg)
    funcs: list[list[PL]] = [[terminal_y] * K for _ in range(T + 2)]
    Ws: list[list[PL | None]] = [[None] * K for _ in range(T + 2)]
    error = 0.0
    n_max = cfg.max_segments if K > 1 else 0        # 单状态没有折点并集，无需剪枝
    for t in range(T, 0, -1):
        for k in range(K):
            if K == 1:
                W, err = funcs[t + 1][0], 0.0
            else:
                W, err = weighted_sum([funcs[t + 1][kk] for kk in range(K)],
                                      P[t - 1][k], lo, hi,
                                      n_max=n_max, eps=cfg.prune_eps)
            error += err
            Ws[t][k] = W
            funcs[t][k] = convolve(kernels[t - 1][k], W).clip(lo, hi)
    return Value(funcs=funcs, Ws=Ws, error=error, T=T, K=K)


def solve_fixed_q(hat: np.ndarray, price: np.ndarray, m: np.ndarray, P: np.ndarray,
                  q: np.ndarray, terminal_y: PL, cfg: Model2Config) -> Value:
    """给定日前采购向量 q 的条件分段 DP，返回 V_t(·,k)（y 空间）。"""
    T, K = len(hat), int(m.shape[1])
    kernels = [[kernel_of(float(hat[t]) + float(m[t, k]) - float(q[t]),
                          float(price[t]), cfg) for k in range(K)] for t in range(T)]
    return backward(kernels, P, terminal_y, cfg)


def solve_deterministic(hat: np.ndarray, price: np.ndarray, terminal_y: PL,
                        cfg: Model2Config) -> tuple[Value, list[list[PL]]]:
    """确定性基准（无紧急购电、无价格惩罚）的值函数与最优动作序列。"""
    kernels = [[stage_kernel(float(hat[t]), float(price[t]), cfg)] for t in range(len(hat))]
    return backward(kernels, np.ones((len(hat), 1, 1)), terminal_y, cfg), kernels


def recover_actions(kernels, value: Value, y0: float, cfg: Model2Config) -> list[float]:
    """正向恢复：在折点候选集上取使当期与后续总代价最小的动作（并列取 |x| 最小）。"""
    T = value.T
    y = y0
    actions: list[float] = []
    for t in range(1, T + 1):
        kernel = kernels[t - 1][0]
        W = value.funcs[t + 1][0]
        cand = list(kernel.knots()) + list(W.knots())
        cand += [y - k for k in W.knots()]
        cand = [x for x in cand
                if kernel.left - 1e-8 <= x <= kernel.right + 1e-8
                and W.left - 1e-8 <= y - x <= W.right + 1e-8]
        if not cand:
            raise RuntimeError(f"正向恢复在第 {t} 时段无可行动作。")
        x = min(cand, key=lambda z: (kernel.eval(z) + W.eval(y - z), abs(z)))
        actions.append(float(x))
        y -= x
    return actions


def candidate_plan(hat: np.ndarray, price: np.ndarray, terminal_y: PL,
                   e0: float, cfg: Model2Config) -> tuple[np.ndarray, list[float]]:
    """确定性采购候选：在给定预测曲线与终端残值下求最优购电计划（非负）。"""
    value, kernels = solve_deterministic(hat, price, terminal_y, cfg)
    actions = recover_actions(kernels, value, -e0, cfg)
    q = np.array([max(float(hat[t]) + psi(x, cfg), 0.0) for t, x in enumerate(actions)])
    return q, actions


def next_day_terminal(hat_next: np.ndarray, price: np.ndarray,
                      cfg: Model2Config) -> tuple[PL, PL]:
    """跨日终端残值 H_d：次日自由终端的价值函数，并以 6000 kWh 为原点归一化。

    返回 (H_E 在 E 空间, H_y 在反射空间)，供终端条件与年末标准化共用。
    """
    terminal = constant(*box_y(cfg), 0.0)
    value, _ = solve_deterministic(hat_next, price, terminal, cfg)
    f_next_e = value.funcs[1][0].reflect()
    base = f_next_e.eval(cfg.e_initial_kwh)
    h_e = PL(f_next_e.xs, f_next_e.ys - base)
    return h_e, h_e.reflect()


# —— 保留水位与终值平均 ---------------------------------------------------------

def reserve_levels(value: Value, price: np.ndarray, cfg: Model2Config) -> np.ndarray:
    """动态保留水位 R_t(k) = max argmin_{e∈[E_min,E_max]} {5c_t·η·e + W_{t+1,k}(e)}。

    取 argmin 区间的**右端**：区间内各点总代价相同（下确界卷积在该区间上平坦），
    右端相当于"不到必要不放电"的保守并列打破规则，对实测偏离预测的情形更稳健。
    """
    T, K = value.T, value.K
    out = np.zeros((T, K))
    for t in range(1, T + 1):
        for k in range(K):
            w_e = value.Ws[t][k].reflect()
            slope = cfg.penalty * float(price[t - 1]) * cfg.eta_dis
            _, right = PL(w_e.xs, w_e.ys + slope * w_e.xs).argmin_interval()
            out[t - 1, k] = min(max(right, cfg.e_min_kwh), cfg.e_max_kwh)
    return out


def average_terminal(h_list: list[PL], cfg: Model2Config) -> PL:
    """全周期均质残值函数 H̄（年末库存标准化用）。"""
    lo, hi = cfg.e_min_kwh, cfg.e_max_kwh
    funcs = [h if h.left <= lo + EPS_DP and h.right >= hi - EPS_DP else h.clip(lo, hi)
             for h in h_list]
    pl, _ = weighted_sum(funcs, np.full(len(funcs), 1.0 / len(funcs)), lo, hi,
                         n_max=cfg.max_segments)
    return pl
