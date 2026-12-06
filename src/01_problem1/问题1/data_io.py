"""Input discovery, schema recognition, and validation for Problem 1."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional
import re
import numpy as np
import pandas as pd


# Unicode escapes keep the source ASCII while recognizing Chinese spreadsheet headers.
TIME_ALIASES = ("\u65f6\u95f4", "\u65f6\u6bb5", "\u65e5\u671f\u65f6\u95f4", "datetime", "timestamp", "time")
PRICE_ALIASES = ("\u7535\u4ef7", "\u5206\u65f6\u7535\u4ef7", "\u8d2d\u7535\u4ef7", "price", "tariff")
LOAD_ALIASES = ("\u5c0f\u533a\u8d1f\u8f7d", "\u8d1f\u8f7d", "\u8d1f\u8377\u529f\u7387", "\u7528\u7535\u8d1f\u8377", "load", "demand")
PV_ALIASES = ("\u5149\u4f0f\u53d1\u7535\u9884\u6d4b\u529f\u7387", "\u5149\u4f0f\u529f\u7387", "\u5149\u4f0f\u9884\u6d4b", "\u5149\u4f0f", "pv", "solar")


@dataclass
class InputData:
    frame: pd.DataFrame
    source_file: Path
    source_sheet: str | int


def _norm(value: object) -> str:
    text = str(value).strip().lower()
    return re.sub(r"[\s_\-()/:\uFF1A]+", "", text)


def _score(column: object, aliases: tuple[str, ...]) -> int:
    c = _norm(column)
    scores = []
    for alias in aliases:
        a = _norm(alias)
        if c == a:
            scores.append(100)
        elif a in c or c in a:
            scores.append(50)
    return max(scores, default=0)


def _find_column(columns, aliases: tuple[str, ...], label: str) -> object:
    scored = sorted((( _score(c, aliases), c) for c in columns), reverse=True, key=lambda x: x[0])
    if not scored or scored[0][0] == 0:
        raise ValueError(f"无法识别{label}列。候选列名：{list(columns)}")
    if len(scored) > 1 and scored[0][0] == scored[1][0] and scored[0][1] != scored[1][1]:
        raise ValueError(f"{label}列识别不唯一：{scored[0][1]!r}, {scored[1][1]!r}；请保留唯一候选列。")
    return scored[0][1]


def _parse_time(series: pd.Series) -> pd.Series:
    # Excel time objects and strings such as 0:00+1 are both accepted.
    if pd.api.types.is_datetime64_any_dtype(series):
        return pd.to_datetime(series)
    text = series.astype(str).str.strip()
    # Preserve full date-time inputs, but never parse a time-only "0:00+1" as a
    # time-zone offset.
    has_date = text.str.contains(r"\d{4}[-/]\d{1,2}[-/]\d{1,2}", regex=True).all()
    if has_date:
        parsed = pd.to_datetime(text, errors="coerce")
        if parsed.notna().all():
            return parsed
    # Time-only data: attach a synthetic date. 附件时间标签是「右端点/结束时刻」：
    # 标签 T 表示区间 [T-10min, T)（附录2：0:00+1 表示 24:00，即当天结束）。
    # 因此统一减 10 分钟换算成区间起点；0:00+1 / 24:00 → 24:00 → 23:50。
    out = []
    for i, value in enumerate(text):
        next_day = value.endswith("+1")
        raw = value[:-2].strip() if next_day else value
        try:
            parts = raw.split(":")
            if len(parts) < 2:
                raise ValueError(raw)
            hours, minutes = int(parts[0]), int(parts[1])
            seconds = float(parts[2]) if len(parts) > 2 else 0.0
            if next_day or (hours == 24 and minutes == 0 and seconds == 0):
                t = pd.Timedelta(hours=24)
            else:
                t = pd.Timedelta(hours=hours, minutes=minutes, seconds=seconds)
            out.append(pd.Timestamp("2000-01-01") + t - pd.Timedelta(minutes=10))
        except Exception:
            out.append(pd.NaT)
    return pd.Series(out, index=series.index)


def _read_candidates(root: Path):
    files = sorted(list(root.rglob("*.xlsx")) + list(root.rglob("*.xls")) + list(root.rglob("*.csv")))
    for path in files:
        if "results" in path.parts or path.name.startswith("问题一调度结果"):
            continue
        if path.suffix.lower() == ".csv":
            yield path, "csv", pd.read_csv(path)
        else:
            try:
                book = pd.ExcelFile(path)
                for sheet in book.sheet_names:
                    yield path, sheet, pd.read_excel(path, sheet_name=sheet)
            except Exception:
                continue


def _canonicalize(frame: pd.DataFrame, path: Path, sheet: str | int) -> Optional[InputData]:
    if frame.empty:
        return None
    try:
        cols = frame.columns
        time_col = _find_column(cols, TIME_ALIASES, "时间")
        price_col = _find_column(cols, PRICE_ALIASES, "电价")
        load_col = _find_column(cols, LOAD_ALIASES, "负荷")
        pv_col = _find_column(cols, PV_ALIASES, "光伏")
    except ValueError:
        return None
    out = pd.DataFrame({
        "时间": _parse_time(frame[time_col]),
        "电价(元/kWh)": pd.to_numeric(frame[price_col], errors="coerce"),
        "负荷(kW)": pd.to_numeric(frame[load_col], errors="coerce"),
        "光伏(kW)": pd.to_numeric(frame[pv_col], errors="coerce"),
    })
    out = out.dropna(how="all").reset_index(drop=True)
    if len(out) != 144:
        return None
    if out.isna().any().any():
        raise ValueError(f"{path.name}/{sheet} 存在缺失或无法解析的数值。")
    if out["时间"].duplicated().any():
        raise ValueError(f"{path.name}/{sheet} 存在重复时间。")
    out = out.sort_values("时间").reset_index(drop=True)
    delta = out["时间"].diff().dropna().dt.total_seconds() / 60
    if len(delta) and not np.allclose(delta.to_numpy(), 10.0, atol=1e-6):
        raise ValueError(f"{path.name}/{sheet} 时间间隔不是连续的 10 分钟。")
    for col in ("电价(元/kWh)", "负荷(kW)", "光伏(kW)"):
        if (out[col] < 0).any():
            raise ValueError(f"{path.name}/{sheet} 的 {col} 含负值。")
    if (out["电价(元/kWh)"] < 0).any():
        raise ValueError("检测到负电价；不等式供电模型会产生非物理购电，请先改用严格平衡或设置购电上限。")
    return InputData(out, path, sheet)


def load_input(root: Path, explicit: Path | None = None) -> InputData:
    candidates = []
    if explicit is not None:
        paths = [explicit]
        iterator = []
        for path in paths:
            if path.suffix.lower() == ".csv":
                iterator.append((path, "csv", pd.read_csv(path)))
            else:
                book = pd.ExcelFile(path)
                iterator.extend((path, s, pd.read_excel(path, sheet_name=s)) for s in book.sheet_names)
    else:
        iterator = _read_candidates(root)
    for path, sheet, frame in iterator:
        try:
            result = _canonicalize(frame, path, sheet)
            if result is not None:
                candidates.append(result)
        except ValueError:
            raise
    if len(candidates) == 1:
        return candidates[0]
    if not candidates:
        raise FileNotFoundError("未找到可唯一识别的 144 时段输入表。请提供含时间、电价、负荷、光伏四列的 xlsx/xls/csv 文件。")
    listing = ", ".join(f"{c.source_file.name}/{c.source_sheet}" for c in candidates)
    raise ValueError(f"识别到多个候选输入，请使用 --input 指定：{listing}")
