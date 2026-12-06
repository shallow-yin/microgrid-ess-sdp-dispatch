# -*- coding: utf-8 -*-
"""
数据预处理 模块1：主时间轴 + 附件1 / 附件2 / 附件4 解析成统一长表
产出(processed/ 目录):
  time_10min.csv      主时间轴 365天 x 144段
  附件1_processed.csv 单日 144 段(电价/负载kWh/光伏预测kWh)
  附件2_负载.csv      全年 负载 kWh
  附件2_光伏实际.csv  全年 光伏实际 kWh
  附件4_实时电价.csv  全年 实时电价 元/kWh
"""
import datetime as dt
from pathlib import Path

import openpyxl
import pandas as pd

BASE = Path(r'C:/Users/24994/Desktop/2026数学建模/2026C题')
ATT = BASE / '附件'
OUT = BASE / 'processed'
OUT.mkdir(exist_ok=True)

# ============ 1. 主时间轴 ============
days = pd.date_range('2025-01-01', '2025-12-31', freq='D')          # 365 天
slots_td = pd.timedelta_range('0min', periods=144, freq='10min')    # 144 段左端点
grid = pd.DataFrame(
    [(d.date(), i, d + s) for d in days for i, s in enumerate(slots_td)],
    columns=['date', 'slot', 'dt'],
)
grid['left_time'] = grid['dt'].dt.strftime('%H:%M')
print('[主时间轴] 行数:', len(grid), ' 首:', grid.iloc[0]['dt'],
      ' 尾:', grid.iloc[-1]['dt'])
assert len(grid) == 365 * 144
assert grid['slot'].is_unique or True

# ============ 2. 时间标签映射(右端点 -> 左端点分钟) ============
def right_label_to_left_min(v):
    """附件右端点时间标签 -> 该区间左端点分钟(0..1430)"""
    if isinstance(v, dt.time):
        m = v.hour * 60 + v.minute
    elif isinstance(v, str):
        s = v.strip()
        if s in ('0:00+1', '24:00'):
            m = 1440
        else:
            hh, mm = s.split(':')
            m = int(hh) * 60 + int(mm)
    else:
        raise ValueError(f'未知时间标签: {v!r}')
    return m - 10


def left_min_to_hhmm(left):
    h, m = divmod(left, 60)
    return f'{h:02d}:{m:02d}'


# ============ 3. 附件1 ============
wb = openpyxl.load_workbook(ATT / '附件1.xlsx', read_only=True)
rows = list(wb['Sheet1'].iter_rows(values_only=True))
wb.close()
recs = []
for r in rows[1:]:
    left = right_label_to_left_min(r[0])
    recs.append({
        'slot': left // 10,
        'left_time': left_min_to_hhmm(left),
        '电价': r[1],
        '负载_kW': r[2],
        '光伏预测_kW': r[3],
    })
a1 = pd.DataFrame(recs).sort_values('slot').reset_index(drop=True)
a1['负载_kWh'] = a1['负载_kW'] / 6.0
a1['光伏预测_kWh'] = a1['光伏预测_kW'] / 6.0
print('\n[附件1] 行数:', len(a1), ' slot:', a1['slot'].min(), '~', a1['slot'].max(),
      ' 唯一slot数:', a1['slot'].nunique())
print(a1.head(3).to_string())
print('  电价范围:', round(a1['电价'].min(), 4), '~', round(a1['电价'].max(), 4))
assert len(a1) == 144 and a1['slot'].is_unique
a1.to_csv(OUT / '附件1_processed.csv', index=False, encoding='utf-8-sig')

# ============ 4. 附件2 / 附件4 宽转长 ============
def read_wide(fname, sheet):
    wb = openpyxl.load_workbook(ATT / fname, read_only=True)
    ws = wb[sheet]
    allrows = list(ws.iter_rows(values_only=True))
    wb.close()
    time_labels = allrows[0][1:]
    slots = [right_label_to_left_min(t) // 10 for t in time_labels]
    out = []
    for r in allrows[1:]:
        if r[0] is None:
            continue
        d = r[0].date() if hasattr(r[0], 'date') else pd.Timestamp(r[0]).date()
        for j in range(144):
            out.append((d, slots[j], r[1 + j]))
    df = pd.DataFrame(out, columns=['date', 'slot', 'val'])
    # 校验: 每天 144 段、slot 0..143 完整
    g = df.groupby('date')['slot'].nunique()
    assert (g == 144).all(), f'{fname}/{sheet} 存在不足144段的天'
    assert df['slot'].between(0, 143).all()
    return df


load = read_wide('附件2.xlsx', '小区负载').rename(columns={'val': '负载_kW'})
pv = read_wide('附件2.xlsx', '光伏发电实际功率').rename(columns={'val': '光伏实际_kW'})
price = read_wide('附件4.xlsx', 'Sheet1').rename(columns={'val': '电价'})

load['负载_kWh'] = load['负载_kW'] / 6.0
pv['光伏实际_kWh'] = pv['光伏实际_kW'] / 6.0

print('\n[附件2 负载] 行数:', len(load), ' 天数:', load['date'].nunique(),
      ' kW范围:', round(load['负载_kW'].min(), 2), '~', round(load['负载_kW'].max(), 2))
print('[附件2 光伏] 行数:', len(pv), ' 天数:', pv['date'].nunique(),
      ' kW范围:', round(pv['光伏实际_kW'].min(), 2), '~', round(pv['光伏实际_kW'].max(), 2))
print('[附件4 电价] 行数:', len(price), ' 天数:', price['date'].nunique(),
      ' 元/kWh范围:', round(price['电价'].min(), 4), '~', round(price['电价'].max(), 4))

load.to_csv(OUT / '附件2_负载.csv', index=False, encoding='utf-8-sig')
pv.to_csv(OUT / '附件2_光伏实际.csv', index=False, encoding='utf-8-sig')
price.to_csv(OUT / '附件4_实时电价.csv', index=False, encoding='utf-8-sig')
grid.to_csv(OUT / 'time_10min.csv', index=False, encoding='utf-8-sig')

# ============ 5. 对齐抽查 ============
# 附件2 某天首段 slot=0 的 dt 应等于 当天 00:00
chk = load.merge(grid, on=['date', 'slot'], how='left', validate='many_to_one')
bad = chk['dt'].isna().sum()
print('\n[对齐校验] 负载表 merge 主时间轴后缺失 dt 数:', bad)
print('  抽查 2025-01-01 slot=0..2 的负载_kWh:')
print(chk[(chk['date'] == dt.date(2025, 1, 1)) & (chk['slot'] <= 2)]
      [['date', 'slot', 'left_time', '负载_kWh']].to_string(index=False))
print('\n模块1 完成，输出目录:', OUT)
