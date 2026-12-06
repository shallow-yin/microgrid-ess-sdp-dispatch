"""v2 日前分项预测、不确定性刻画与历史情景库。"""

from __future__ import annotations

import datetime as _dt
from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import Ridge

from config import Model2Config


# ══════════════════════════════════════════════════════════════════════════════
# 1、预测发布与冻结
# ══════════════════════════════════════════════════════════════════════════════
# 唯一正式规则：日电量水平 × 最近 3 个同类型日归一化形状，
# 光伏使用最近 7 个已结束日的同刻均值。1 月 15 日起发布并沉淀正式残差。




class LevelRidge:
    """负荷日总量水平的滚动 Ridge（替换「昨天总量 + 类型切换缩放」）。

    特征只用 < known 天、严格因果；retrain_every 控制滚动/冻结：
    7=每 7 天重训一次；设很大值 = 首次有样本训一次后冻结。模型未就绪时退回昨天总量。
    """

    def __init__(self, train_window: int = 30, retrain_every: int = 7,
                 alpha: float = 1.0):
        self.train_window = train_window
        self.retrain_every = retrain_every
        self.alpha = alpha
        self.model: Ridge | None = None
        self.last_trained = -10 ** 9

    @staticmethod
    def _month(d: int) -> int:
        return (_dt.date(2025, 1, 1) + _dt.timedelta(days=d)).month

    def _features(self, daily_total: np.ndarray, known: int) -> np.ndarray:
        def total(j: int) -> float:
            return float(daily_total[j]) if 0 <= j < len(daily_total) else 0.0

        lo7, lo14 = max(0, known - 7), max(0, known - 14)
        return np.array([
            total(known - 1),                                        # 昨日总量
            total(known - 7),                                        # 上周同日总量
            float(daily_total[lo7:known].mean()) if known > lo7 else 0.0,   # 近 7 日均量
            float(daily_total[lo14:known].mean()) if known > lo14 else 0.0,  # 近 14 日均量
            float((known + 2) % 7),                                  # 星期几 0..6
            1.0 if (known + 2) % 7 >= 5 else 0.0,                    # 是否周末
            float(np.sin(2 * np.pi * self._month(known) / 12)),      # 月份 sin
            float(np.cos(2 * np.pi * self._month(known) / 12)),      # 月份 cos
        ])

    def maybe_retrain(self, daily_total: np.ndarray, known: int) -> None:
        if self.model is None or known - self.last_trained >= self.retrain_every:
            lo = max(1, known - self.train_window)
            Xs, ys = [], []
            for j in range(lo, known):
                Xs.append(self._features(daily_total, j))
                ys.append(float(daily_total[j]))
            if len(Xs) >= 5:
                self.model = Ridge(alpha=self.alpha).fit(
                    np.vstack(Xs), np.asarray(ys, dtype=float))
                self.last_trained = known

    def predict(self, daily_total: np.ndarray, known: int) -> float:
        if self.model is None:
            return float(daily_total[known - 1]) if known >= 1 else float(daily_total[0])
        return float(self.model.predict(
            self._features(daily_total, known).reshape(1, -1))[0])


@dataclass
class FrozenForecaster:
    net: np.ndarray                      # (365,144) 实测净负荷电量
    cfg: Model2Config = Model2Config()
    load_kw: np.ndarray | None = None
    pv_kw: np.ndarray | None = None

    def __post_init__(self) -> None:
        self.hat = np.full_like(self.net, np.nan)      # 存档的“当日发布”预测
        self.level_ridge = LevelRidge(self.cfg.ridge_train_window,
                                      self.cfg.ridge_retrain_every,
                                      self.cfg.ridge_alpha)

    # —— 固定日类型：2025-01-01 为周三，周五/周六为低负荷类型 0
    @staticmethod
    def day_type(d: int) -> int:
        return 0 if d % 7 in (2, 3) else 1

    # —— 冷启动：只使用目标日前已经结束的历史日
    def cold_start(self, d: int) -> np.ndarray:
        m = min(d, self.cfg.pv_history_days)
        if m <= 0:
            return np.zeros(self.net.shape[1])          # 首日无任何历史
        return self.net[d - m:d].mean(axis=0)

    def _component(self, target: int, history_end: int | None = None) -> np.ndarray:
        """问题三型负荷预测 + 问题二 7 日历史光伏预测。

        ``history_end`` 是可读取的历史边界，采用半开区间 ``[0, history_end)``。
        这使得预测当天和预测次日都能调用同一条因果规则。
        """
        if self.load_kw is None or self.pv_kw is None:
            return self.cold_start(target)
        end = min(max(int(history_end if history_end is not None else target), 0), target)
        if end <= 0:
            return np.zeros(self.net.shape[1])

        load_hat = self._load_forecast_kwh(target, end)
        hist = np.arange(end)
        pv_hist = hist[-self.cfg.pv_history_days:]
        pv_hat = np.maximum(self.pv_kw[pv_hist].mean(axis=0), 0.0) if pv_hist.size else np.zeros(self.net.shape[1])
        return load_hat - pv_hat * self.cfg.dt_h

    def _load_forecast_kwh(self, target: int, history_end: int,
                           base_total: float | None = None,
                           base_type: int | None = None) -> np.ndarray:
        """Return the v2 load forecast in kWh, including next-day recursion."""
        end = min(max(int(history_end), 0), target)
        if end <= 0:
            return np.zeros(self.net.shape[1])
        load_kwh = np.maximum(self.load_kw, 0.0) * self.cfg.dt_h
        daily_total = load_kwh.sum(axis=1)
        hist = np.arange(end)
        same = hist[np.array([self.day_type(i) == self.day_type(target) for i in hist])]
        shape_days = same[-self.cfg.load_shape_days:]
        if shape_days.size == 0:
            shape_days = hist[-self.cfg.load_shape_days:]
        valid = daily_total[shape_days] > 1e-12
        shape_days = shape_days[valid]
        shape = ((load_kwh[shape_days] / daily_total[shape_days, None]).mean(axis=0)
                 if shape_days.size else np.full(self.net.shape[1], 1.0 / self.net.shape[1]))

        previous = end - 1
        if base_total is None and self.cfg.use_ridge_level:
            # 水平项交给滚动 Ridge：特征只读 < end 天，随 maybe_retrain 滚动重训
            self.level_ridge.maybe_retrain(daily_total, end)
            target_total = self.level_ridge.predict(daily_total, end)
        else:
            target_total = float(daily_total[previous]) if base_total is None else float(base_total)
            previous_type = self.day_type(previous) if base_type is None else int(base_type)
            if self.day_type(target) != previous_type:
                lo = max(1, end - self.cfg.type_switch_window_days)
                changes = []
                for i in range(lo, end):
                    if self.day_type(i) == self.day_type(i - 1):
                        continue
                    if daily_total[i] > 1e-12 and daily_total[i - 1] > 1e-12:
                        changes.append(float(np.log(daily_total[i] / daily_total[i - 1]) /
                                            (self.day_type(i) - self.day_type(i - 1))))
                if changes:
                    target_total *= float(np.exp(np.median(changes) *
                                                 (self.day_type(target) - previous_type)))
        return target_total * shape

    def issue(self, d: int) -> np.ndarray:
        """第 d 天 0:00 发布并冻结的当日预测。"""
        if np.isfinite(self.hat[d]).all():
            return self.hat[d].copy()
        if self.load_kw is not None and self.pv_kw is not None and d >= self.cfg.mature_forecast_start:
            value = self._component(d, history_end=d)
        else:
            value = self.cold_start(d)
        self.hat[d] = value
        return value

    def issue_next(self, d: int) -> np.ndarray:
        """第 d 天 0:00 预估第 d+1 天全景曲线：当日实测尚未发生，用 n̂_d 顶替。

        `issue(d)` 尚未调用时 `hat[d]` 为 NaN；NaN 会一路污染整套 DP——折线求值全为
        NaN 后 `min` 的 NaN 比较恒为假，正向恢复会静默返回**任意**动作。这里显式退回
        当日实测值兜底，宁可预测略乐观也不能静默出错。
        """
        if self.load_kw is not None and self.pv_kw is not None and d + 1 >= self.cfg.mature_forecast_start:
            # 次日水平从当天已发布的预测日电量递推，不能读取当天实测日电量。
            predicted_today_total = float(self._load_forecast_kwh(d, history_end=d).sum())
            target = d + 1
            next_load = self._load_forecast_kwh(
                target, history_end=d, base_total=predicted_today_total,
                base_type=self.day_type(d))
            pv_hist = np.arange(d)[-self.cfg.pv_history_days:]
            pv_hat = (np.maximum(self.pv_kw[pv_hist].mean(axis=0), 0.0)
                      if pv_hist.size else np.zeros(self.net.shape[1]))
            return next_load - pv_hat * self.cfg.dt_h
        m = min(d, self.cfg.pv_history_days)                 # 只使用 d-1 及更早的已结束日
        return self.net[d - m:d].mean(axis=0) if m > 0 else np.zeros(self.net.shape[1])

    # —— 残差存档：一经发布即锁定，后续不得覆写
    def residual(self, d: int) -> np.ndarray | None:
        if d <= 0 or np.isnan(self.hat[d]).all():
            return None
        return self.net[d] - self.hat[d]

    def frozen_residual(self, d: int) -> np.ndarray | None:
        """第 d 天在**实际使用的预测规则**下的残差。

        情景库必须由"正式回测期真正启用的那条预测规则"的残差构成。若直接取存档残差，
        1 月冷启动（同刻均值）的粗预测会被当成冻结规则的误差：实测前者逐时段标准差
        157.6 kWh、经验 80% 分位合计 15 378 kWh，后者仅 43.6 kWh 与 3 270 kWh，
        风险被高估约 4 倍，u 分位候选会过度投保，买进来的电量无处置放只能弃掉。

        若预测尚未归档，则按同一 v2 规则因果重放；正式残差库只在入口中选取
        1 月 15 日及之后的成熟预测日。
        """
        if d <= 0:
            return None
        if np.isfinite(self.hat[d]).all():
            return self.net[d] - self.hat[d]
        if d >= self.cfg.mature_forecast_start and self.load_kw is not None and self.pv_kw is not None:
            return self.net[d] - self._component(d, history_end=d)
        return self.net[d] - self.cold_start(d)

    def residual_matrix(self, days) -> np.ndarray:
        rows = [self.frozen_residual(d) for d in days]
        rows = [r for r in rows if r is not None]
        return np.vstack(rows) if rows else np.zeros((0, self.net.shape[1]))


# ══════════════════════════════════════════════════════════════════════════════
# 2、残差三状态模型与情景库（原 scenarios.py）
# ══════════════════════════════════════════════════════════════════════════════
# 残差情景库 → 逐时段三状态离散 → 宏观窗收缩转移核。
#
# 三状态：按历史残差在**同一时段**的经验三分位数划档（相对偏低/居中/相对偏高），
# 各档以组内样本均值作为代表性条件残差 m_{t,k}。
#
# 转移核：为避免 10 分钟单时段样本稀疏导致估计奇异，全天按 6 个 4 小时窗共享
# 转移频率，并施加 Laplace 收缩：
#     P̂_t(k'|k) = (f_{kk'} + λ·π_{k'}) / (f_k + λ),  t ∈ 窗 h
# 其中 π 为全天全局边际转移频率，λ 为收缩强度。
#
# 残差样本不足时（M < min_state_days）退化为单状态 K=1，这是题面允许的退化情形，
# 也是 1 月冷启动期的自然形态。




@dataclass
class StateModel:
    K: int                       # 状态数（1 或 3）
    m: np.ndarray                # (144, K) 各状态代表性条件残差（kWh）
    P: np.ndarray                # (144, K, K) 条件转移核
    a: np.ndarray                # (144,) 下三分位阈值
    b: np.ndarray                # (144,) 上三分位阈值
    q_u: np.ndarray              # (144,) 经验 u 分位残差（构造分位候选用）
    scen: np.ndarray             # (M, 144) 情景净负荷（kWh）
    states: np.ndarray           # (M, 144) 各情景的离散状态（1..K）
    M: int                       # 情景样本量

    def state_of(self, residual_row: np.ndarray) -> np.ndarray:
        """把一条实测残差轨迹映射成离散状态序列（供日内因果控制律索引）。"""
        if self.K == 1:
            return np.ones(len(residual_row), dtype=int)
        out = np.ones(len(residual_row), dtype=int)
        out[residual_row >= self.a] = 2
        out[residual_row >= self.b] = 3
        return out


def _quantile(values: np.ndarray, q: float) -> float:
    return float(np.quantile(values, q, method="linear"))


def build_state_model(hat: np.ndarray, library: np.ndarray,
                      cfg: Model2Config = Model2Config()) -> StateModel:
    """由预测基准线与历史残差库构建状态模型与情景集。"""
    T = len(hat)
    M = int(library.shape[0]) if library.size else 0

    if M < cfg.min_state_days:
        # 退化：样本不足时用单状态（代表残差取已入库残差的均值，空库取 0）
        rep = library.mean(axis=0) if M else np.zeros(T)
        scenario = hat[None, :] + (library if M else np.zeros((1, T)))
        return StateModel(K=1, m=rep[:, None], P=np.ones((T, 1, 1)),
                          a=np.zeros(T), b=np.zeros(T), q_u=rep.copy(),
                          scen=scenario, states=np.ones((max(M, 1), T), dtype=int), M=M)

    a = np.array([_quantile(library[:, t], 1.0 / 3.0) for t in range(T)])
    b = np.array([_quantile(library[:, t], 2.0 / 3.0) for t in range(T)])

    states = np.ones((M, T), dtype=int)
    states[library >= a[None, :]] = 2
    states[library >= b[None, :]] = 3

    # 各状态代表性条件残差：组内均值；偶发空组用预先规定的分位代表值回退
    m = np.zeros((T, 3))
    for t in range(T):
        for k, fallback in ((1, a[t]), (2, 0.5 * (a[t] + b[t])), (3, b[t])):
            group = library[states[:, t] == k, t]
            m[t, k - 1] = float(group.mean()) if group.size else float(fallback)

    # 宏观窗内的转移频数（只统计窗内相邻时段 t → t+1）
    width = T // cfg.n_windows
    counts = np.zeros((cfg.n_windows, 3, 3))
    for h in range(cfg.n_windows):
        lo, hi = h * width, (h + 1) * width
        for t in range(lo, hi - 1):
            for j in range(M):
                counts[h, states[j, t] - 1, states[j, t + 1] - 1] += 1.0
    total = counts.sum()
    marginal = counts.sum(axis=(0, 1)) / total if total > 0 else np.full(3, 1.0 / 3.0)

    P = np.zeros((T, 3, 3))
    for t in range(T):
        h = cfg.window_of(t + 1)
        row_sums = counts[h].sum(axis=1, keepdims=True)
        P[t] = (counts[h] + cfg.shrink_lambda * marginal[None, :]) / \
               (row_sums + cfg.shrink_lambda)

    q_u = np.array([_quantile(library[:, t], cfg.quantile_u) for t in range(T)])
    return StateModel(K=3, m=m, P=P, a=a, b=b, q_u=q_u,
                      scen=hat[None, :] + library, states=states, M=M)
